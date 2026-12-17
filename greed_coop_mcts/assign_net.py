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
            float(now) / 5000.0,
            float(n_free) / 20.0,
            float(n_cand) / 20.0,
            float(n_urg) / 10.0,
            float(busy_ratio),
            float(slots) / 8.0,
            pressure,
            rt_f / 400.0,
            1.0 if urg > 0 and miss > 0 else 0.0,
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

    def score_pairs(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, F) -> (N,)
        return self.pair(x).squeeze(-1)

    def priority_boost(self, x: torch.Tensor) -> torch.Tensor:
        return self.pri(x).squeeze(-1)

    def value_of(self, x: torch.Tensor) -> torch.Tensor:
        return self.value(x.mean(dim=0, keepdim=True)).squeeze()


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
    ):
        self.device = device
        self.net = net or AssignPriorityNet()
        self.net.to(device)
        self.temperature = float(max(1e-3, temperature))
        self.explore = bool(explore)
        # Soft anchor: logits += -rule_blend * zscore(rule_cost). Annealed in train.
        self.rule_blend = float(max(0.0, rule_blend))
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
    ) -> List[Tuple[str, str, dict]]:
        if slots <= 0 or not free_agvs or not candidates:
            return []
        # No forced urgent-first rule — net must discover SLA structure.
        remaining_agv = list(free_agvs)
        remaining_cand = list(candidates)
        drops = dropoffs or {}
        load = Counter(dest_load)
        out: List[Tuple[str, str, dict]] = []
        n_urg0 = sum(1 for c in candidates if is_urgent(c[1]))

        while len(out) < int(slots) and remaining_agv and remaining_cand:
            feats: List[np.ndarray] = []
            meta: List[Tuple[int, int, float, float]] = []  # agv_i, cand_i, d_pick, d_trip
            rule_costs: List[float] = []
            for ai, agv in enumerate(remaining_agv):
                a = pose[agv][:2]
                for ci, (st, task, door, dest) in enumerate(remaining_cand):
                    dproxy = drops[dest] if dest in drops else door
                    d_pick = float(spath(a, door))
                    d_trip = float(spath(door, dproxy))
                    dl = float(load.get(dest, 0))
                    feats.append(
                        pair_features(
                            task=task,
                            d_pick=d_pick,
                            d_trip=d_trip,
                            dest_load=dl,
                            now=int(now),
                            release_t=int(release_t),
                            n_free=len(remaining_agv),
                            n_cand=len(remaining_cand),
                            n_urg=n_urg0,
                            busy_ratio=float(busy_ratio),
                            slots=int(slots) - len(out),
                        )
                    )
                    # Lightweight rule cost aligned with task_assign pillars.
                    urg = 1.0 if is_urgent(task) else 0.0
                    rt = parse_remaining_time(task.get("remaining_time"))
                    eta = _eta(d_pick, d_trip)
                    # dest_load + mild path-length proxy for congestion.
                    cval = d_pick + (0.35 * d_trip if urg else 0.0) + (
                        7.0 if urg else 16.0
                    ) * dl
                    # Path length itself proxies congestion exposure.
                    cval += 0.15 * float(d_pick) + (0.08 * float(d_trip) if urg else 0.0)
                    if urg and rt is not None:
                        slack = float(int(release_t) + int(rt) - int(now))
                        if eta > max(0.0, slack):
                            cval += 40.0 * (eta - max(0.0, slack))
                        cval *= 0.55
                    rule_costs.append(float(cval))
                    meta.append((ai, ci, d_pick, d_trip))
            if not feats:
                break
            costs_np = np.asarray(rule_costs, dtype=np.float32)
            expert = int(np.argmin(costs_np))
            x = torch.as_tensor(
                np.stack(feats), dtype=torch.float32, device=self.device
            )
            with torch.set_grad_enabled(self.net.training and self.explore):
                logits = self.net.score_pairs(x)
                if self.rule_blend > 0:
                    c = torch.as_tensor(costs_np, device=self.device)
                    c = (c - c.mean()) / (c.std() + 1e-6)
                    logits = logits - float(self.rule_blend) * c
                logits = logits / self.temperature
                dist = torch.distributions.Categorical(logits=logits)
                if self.explore:
                    act = int(dist.sample().item())
                    self.n_explore += 1
                else:
                    act = int(torch.argmax(logits).item())
                logp = float(dist.log_prob(torch.tensor(act, device=self.device)).item())
                ent = float(dist.entropy().item())

            ai, ci, d_pick, d_trip = meta[act]
            st, task, door, dest = remaining_cand[ci]
            agv = remaining_agv[ai]
            # Dense shaping: SLA miss risk (exploration still free to ignore).
            dense = 0.0
            if is_urgent(task):
                rt = parse_remaining_time(task.get("remaining_time"))
                if rt is not None:
                    slack = float(int(release_t) + int(rt) - int(now))
                    miss = _eta(d_pick, d_trip) - max(0.0, slack)
                    dense = -0.05 * max(0.0, miss) / 50.0
                    if miss <= 0:
                        dense += 0.02
                else:
                    dense = -0.01 * float(d_pick) / 40.0
            else:
                dense = -0.005 * float(d_pick) / 40.0

            if self.explore:
                self.rollout.steps.append(
                    AssignStep(
                        feats=np.stack(feats),
                        action=act,
                        log_prob=logp,
                        entropy=ent,
                        dense_r=float(dense),
                        expert_action=int(expert),
                        rule_costs=costs_np,
                    )
                )
            out.append((agv, st, dict(task)))
            remaining_agv.pop(ai)
            remaining_cand.pop(ci)
            if dest:
                load[dest] += 1
            self.n_decisions += 1
        return out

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
    net.load_state_dict(blob["state_dict"])
    net.eval()
    return net
