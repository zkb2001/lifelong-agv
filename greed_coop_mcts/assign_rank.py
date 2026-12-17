"""Offline ranking residual on rule assign cost (IL / pairwise preference).

NOT free-explore RL. Δcost is clipped and added on top of D-TP rule cost with
``rule_blend`` floor ≥ 1 (rule remains the base).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from greed_coop_mcts.paths import CKPT
from greed_coop_mcts.urgent_tasks import is_urgent, parse_remaining_time

RANK_FEAT = 12
RANK_CKPT = CKPT / "assign_rank_v1.pt"
# Residual clip in path-length units.
DELTA_CLIP = 12.0


class RankResidualNet(nn.Module):
    def __init__(self, feat_dim: int = RANK_FEAT, hidden: int = 48):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.net = nn.Sequential(
            nn.Linear(self.feat_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def rank_features(
    *,
    task: dict,
    d_pick: float,
    d_trip: float,
    dest_load: float,
    path_cong_pick: float,
    path_cong_trip: float,
    unload_near: float,
    now: int,
    release_t: int = 0,
) -> np.ndarray:
    urg = 1.0 if is_urgent(task) else 0.0
    rt = parse_remaining_time(task.get("remaining_time"))
    rt_f = float(rt) if rt is not None else 400.0
    slack = (
        float(int(release_t) + int(rt) - int(now)) if rt is not None else 400.0
    )
    eta = 1.35 * (float(d_pick) + float(d_trip)) + 8.0
    miss = max(0.0, eta - max(0.0, slack))
    return np.asarray(
        [
            float(d_pick) / 40.0,
            float(d_trip) / 40.0,
            float(dest_load) / 8.0,
            float(path_cong_pick) / 40.0,
            float(path_cong_trip) / 40.0,
            float(unload_near) / 6.0,
            urg,
            np.clip(slack / 400.0, -2.0, 2.0),
            eta / 400.0,
            miss / 200.0,
            rt_f / 400.0,
            float(now) / 5000.0,
        ],
        dtype=np.float32,
    )


class RankResidualPolicy:
    """Runtime Δcost residual with clip + optional rule_blend floor (≥1)."""

    def __init__(
        self,
        net: Optional[RankResidualNet] = None,
        *,
        device: str = "cpu",
        clip: float = DELTA_CLIP,
        rule_blend: float = 1.0,
        scale: float = 1.0,
    ):
        self.device = device
        self.net = net or RankResidualNet()
        self.net.to(device)
        self.net.eval()
        self.clip = float(max(0.0, clip))
        # Floor ≥1: residual never replaces rule; only mild reordering.
        self.rule_blend = float(max(1.0, rule_blend))
        self.scale = float(scale)

    def delta(
        self,
        *,
        task: dict,
        d_pick: float,
        d_trip: float,
        dest_load: float,
        path_cong_pick: float = 0.0,
        path_cong_trip: float = 0.0,
        unload_near: float = 0.0,
        now: int = 0,
        release_t: int = 0,
    ) -> float:
        f = rank_features(
            task=task,
            d_pick=d_pick,
            d_trip=d_trip,
            dest_load=dest_load,
            path_cong_pick=path_cong_pick,
            path_cong_trip=path_cong_trip,
            unload_near=unload_near,
            now=now,
            release_t=release_t,
        )
        x = torch.as_tensor(f, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            raw = float(self.net(x).item())
        # Scale by 1/rule_blend so stronger blend → smaller residual influence.
        d = float(self.scale) * raw / float(self.rule_blend)
        return float(np.clip(d, -self.clip, self.clip))

    def as_fn(self):
        def _fn(**kwargs) -> float:
            return self.delta(**kwargs)

        return _fn


def save_rank(net: RankResidualNet, path: Path | None = None, **meta) -> Path:
    path = Path(path or RANK_CKPT)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "meta": meta}, path)
    return path


def load_rank(
    path: Path | None = None, *, device: str = "cpu"
) -> Optional[RankResidualNet]:
    path = Path(path or RANK_CKPT)
    if not path.is_file():
        return None
    try:
        blob = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=device)
    sd = blob.get("state_dict") if isinstance(blob, dict) else None
    if sd is None:
        return None
    net = RankResidualNet()
    net.load_state_dict(sd)
    net.to(device)
    net.eval()
    return net


def resolve_rank_policy(*, device: str = "cpu") -> Optional[RankResidualPolicy]:
    """Env: GREED_ASSIGN_RANK=1 (or auto when ckpt exists) + optional CKPT path."""
    v = str(os.environ.get("GREED_ASSIGN_RANK", "")).strip().lower()
    if v in ("0", "false", "off", "no"):
        return None
    # Default off unless explicitly on OR ckpt path is set.
    ckpt = str(os.environ.get("GREED_ASSIGN_RANK_CKPT", "") or "").strip()
    if v not in ("1", "true", "yes", "on") and not ckpt:
        # Auto-enable when default ckpt file exists (jsonl baseline parity).
        if not RANK_CKPT.is_file():
            return None
    ckpt = str(os.environ.get("GREED_ASSIGN_RANK_CKPT", "") or "").strip()
    path = Path(ckpt) if ckpt else RANK_CKPT
    net = load_rank(path, device=device)
    if net is None:
        return None
    try:
        blend = float(os.environ.get("GREED_ASSIGN_RANK_BLEND", "1.0") or 1.0)
    except ValueError:
        blend = 1.0
    try:
        clip = float(os.environ.get("GREED_ASSIGN_RANK_CLIP", str(DELTA_CLIP)) or DELTA_CLIP)
    except ValueError:
        clip = DELTA_CLIP
    return RankResidualPolicy(
        net, device=device, clip=clip, rule_blend=max(1.0, blend)
    )
