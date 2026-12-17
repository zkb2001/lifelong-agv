"""Learned assign + SLA priority scorer (self-explore RL).

Legal action space only: score (AGV, task-candidate) pairs; motion stays RRSC.
No hand-crafted PGTM cost inside the net — exploration discovers pairings.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from greed_coop_mcts.paths import CKPT
from greed_coop_mcts.urgent_tasks import is_urgent, parse_remaining_time

Cell = Tuple[int, int]
SPath = Callable[..., int]
PoseMap = Dict[str, Sequence]

PAIR_FEAT = 16
PRI_FEAT = 8
ASSIGN_CKPT = CKPT / "assign_policy_v1.pt"
ASSIGN_IL_CKPT = CKPT / "assign_il_v1.pt"


def _eta(d_pick: float, d_trip: float) -> float:
    return 1.35 * (float(d_pick) + float(d_trip)) + 8.0


def pair_features(
    *,
    task: dict,
    d_pick: float,
    d_trip: float,
    dest_load: float,
    now: int,
    release_t: int,
    n_free: int,
    n_cand: int,
    n_urg: int,
    busy_ratio: float,
    slots: int,
    is_steal: float = 0.0,
    path_cong: float = 0.0,
    unload_near: float = 0.0,
) -> np.ndarray:
    urg = 1.0 if is_urgent(task) else 0.0
    rt = parse_remaining_time(task.get("remaining_time"))
    rt_f = float(rt) if rt is not None else 400.0
    deadline = int(release_t) + int(rt) if rt is not None else int(now) + 10**9
    slack = float(deadline - int(now))
    eta = _eta(d_pick, d_trip)
    miss = eta - max(0.0, slack)
    pressure = 0.0
    if rt is not None and rt_f > 0:
        pressure = max(0.0, 1.0 - max(0.0, slack) / rt_f)
    f = np.asarray(
        [
            float(d_pick) / 40.0,
            float(d_trip) / 40.0,
            float(dest_load) / 8.0,
            urg,
            np.clip(slack / 400.0, -2.0, 2.0),
            eta / 400.0,
            np.clip(miss / 400.0, -2.0, 2.0),
            float(path_cong) / 40.0,
            float(n_free) / 20.0,
            float(n_cand) / 20.0,
            float(n_urg) / 10.0,
            float(busy_ratio),
            float(slots) / 8.0,
            pressure,
            rt_f / 400.0,
            float(unload_near) / 8.0,
        ],
        dtype=np.float32,
    )
    assert f.shape == (PAIR_FEAT,)
    return f


def priority_features(
    *,
    urgent: bool,
    remaining_time: Optional[int],
    now: int,
    path_len: int,
    loaded: bool,
    assigned: bool,
) -> np.ndarray:
    rt = int(remaining_time) if remaining_time is not None else 400
    slack = float(rt - int(now))  # release_t=0 convention for CSV
    eta = 1.35 * float(max(0, path_len)) + 8.0
    miss = eta - max(0.0, slack)
    return np.asarray(
        [
            1.0 if urgent else 0.0,
            np.clip(slack / 400.0, -2.0, 2.0),
            eta / 400.0,
            np.clip(miss / 400.0, -2.0, 2.0),
            float(rt) / 400.0,
            1.0 if loaded else 0.0,
            1.0 if assigned else 0.0,
            max(0.0, 1.0 - max(0.0, slack) / max(1.0, float(rt))),
        ],
        dtype=np.float32,
    )


class AssignPriorityNet(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.pair = nn.Sequential(
            nn.Linear(PAIR_FEAT, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.pri = nn.Sequential(
            nn.Linear(PRI_FEAT, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.value = nn.Sequential(
            nn.Linear(PAIR_FEAT, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.defer = nn.Sequential(
            nn.Linear(PAIR_FEAT, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        # Default: do not defer until IL sees teacher skip-Normal labels.
        nn.init.constant_(self.defer[-1].bias, -2.0)

    def score_pairs(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, F) -> (N,)
        return self.pair(x).squeeze(-1)

    def priority_boost(self, x: torch.Tensor) -> torch.Tensor:
        return self.pri(x).squeeze(-1)

    def value_of(self, x: torch.Tensor) -> torch.Tensor:
        return self.value(x.mean(dim=0, keepdim=True)).squeeze()

    def defer_logit(self, x: torch.Tensor) -> torch.Tensor:
        return self.defer(x.mean(dim=0, keepdim=True)).squeeze()


@dataclass
class AssignStep:
    feats: np.ndarray  # (N, F) candidates considered
    action: int
    log_prob: float
    entropy: float
    dense_r: float = 0.0
    expert_action: int = -1  # rule-cost argmin (BC anchor), -1 if n/a
    rule_costs: Optional[np.ndarray] = None


@dataclass
class AssignRollout:
    steps: List[AssignStep] = field(default_factory=list)
    episode_r: float = 0.0


class AssignPolicy:
    """Runtime wrapper: explore (sample) or greedy match."""

    def __init__(
        self,
        net: Optional[AssignPriorityNet] = None,
        *,
        device: str = "cpu",
        temperature: float = 1.0,
        explore: bool = False,
        rule_blend: float = 0.0,
        record_il: bool = False,
    ):
        self.device = device
        self.net = net or AssignPriorityNet()
        self.net.to(device)
        self.temperature = float(max(1e-3, temperature))
        self.explore = bool(explore)
        # IL eval: keep 0 so the net is the scorer (not a rule residual).
        self.rule_blend = float(max(0.0, rule_blend))
        self.record_il = bool(record_il)
        self.boost_meeting = False
        self.pad_steal = False
        self.rollout = AssignRollout()
        self.n_decisions = 0
        self.n_explore = 0

    def reset_rollout(self) -> None:
        self.rollout = AssignRollout()

    def match(
        self,
        *,
        free_agvs: Sequence[str],
        candidates: Sequence[Tuple[str, dict, Cell, str]],
        pose: PoseMap,
        spath: SPath,
        dest_load: Counter,
        slots: int,
        dropoffs: Optional[Dict[str, Cell]] = None,
        now: int = 0,
        release_t: int = 0,
        busy_ratio: float = 0.0,
        assigned: Optional[Dict[str, dict]] = None,
        n_urg_queued: int = 0,
        serial_mode: bool = False,
        **_kw,
    ) -> List[Tuple[str, str, dict]]:
        # Feasible-set ranker. The mask (zero-miss, or min-miss if none)
        # stays structural. The net only orders AGVs that still meet SLA.
        from greed_coop_mcts.sla_oracle import SLAOraclePolicy

        teacher = getattr(self, "_sla_teacher", None)
        if teacher is None:
            teacher = SLAOraclePolicy()
            self._sla_teacher = teacher
        teacher.dump_il = False
        teacher.choose_feasible = self._choose_feasible
        pairs = teacher.match(
            free_agvs=free_agvs,
            candidates=candidates,
            pose=pose,
            spath=spath,
            dest_load=dest_load,
            slots=slots,
            dropoffs=dropoffs,
            now=now,
            release_t=release_t,
            busy_ratio=busy_ratio,
            assigned=assigned,
            n_urg_queued=n_urg_queued,
            serial_mode=serial_mode,
            **_kw,
        )
        self.n_decisions = int(getattr(teacher, "n_decisions", 0) or 0)
        return pairs

    def _choose_feasible(self, rows) -> str:
        feats = np.stack([r.feat for r in rows])
        x = torch.as_tensor(feats, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logits = self.net.score_pairs(x)
        act = int(torch.argmax(logits).item())
        act = max(0, min(act, len(rows) - 1))
        return str(rows[act].agv)

    def learned_priority_boost(
        self,
        *,
        urgent: bool,
        remaining_time: Optional[int],
        now: int,
        path_len: int,
        loaded: bool,
        assigned: bool,
    ) -> float:
        if not urgent:
            return 0.0
        f = priority_features(
            urgent=urgent,
            remaining_time=remaining_time,
            now=now,
            path_len=path_len,
            loaded=loaded,
            assigned=assigned,
        )
        x = torch.as_tensor(f, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            # Scale to meeting priority magnitude (1e5..1e6 band).
            raw = float(self.net.priority_boost(x).item())
        return float(np.clip(raw, -2.0, 8.0) * 1.5e5)


def save_assign_policy(net: AssignPriorityNet, path: Path | None = None, **meta) -> Path:
    path = Path(path or ASSIGN_CKPT)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "meta": meta}, path)
    return path


def load_assign_policy(
    path: Path | None = None, *, device: str = "cpu"
) -> Optional[AssignPriorityNet]:
    path = Path(path or ASSIGN_CKPT)
    if not path.is_file():
        return None
    blob = torch.load(path, map_location=device, weights_only=False)
    net = AssignPriorityNet().to(device)
    sd = blob["state_dict"]
    try:
        net.load_state_dict(sd)
    except RuntimeError:
        net.load_state_dict(sd, strict=False)
    net.eval()
    return net
