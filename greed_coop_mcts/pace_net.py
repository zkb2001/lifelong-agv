"""PACE-lite: short-horizon congestion externality on claim cost.

Predicts marginal fleet wait / congestion from candidate path features.
Only added to claim ranking — never replaces RRSC / Meeting-RH.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from greed_coop_mcts.paths import CKPT

PACE_FEAT = 8
PACE_CKPT = CKPT / "pace_ext_v1.pt"
EXT_CLIP = 10.0


class PaceNet(nn.Module):
    def __init__(self, feat_dim: int = PACE_FEAT, hidden: int = 32):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.net = nn.Sequential(
            nn.Linear(self.feat_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Softplus(),  # non-negative externality
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def pace_features(
    *,
    d_pick: float,
    d_trip: float,
    path_cong: float,
    dest_load: float,
    unload_near: float,
    urgent: bool,
    busy_ratio: float = 0.5,
    fleet_n: float = 10.0,
) -> np.ndarray:
    return np.asarray(
        [
            float(d_pick) / 40.0,
            float(d_trip) / 40.0,
            float(path_cong) / 40.0,
            float(dest_load) / 8.0,
            float(unload_near) / 6.0,
            1.0 if urgent else 0.0,
            float(busy_ratio),
            float(fleet_n) / 30.0,
        ],
        dtype=np.float32,
    )


class PacePolicy:
    def __init__(
        self,
        net: Optional[PaceNet] = None,
        *,
        device: str = "cpu",
        lam: float = 1.0,
        clip: float = EXT_CLIP,
        busy_ratio: float = 0.5,
        fleet_n: float = 10.0,
        heuristic: bool = False,
    ):
        self.device = device
        self.net = net or PaceNet()
        self.net.to(device)
        self.net.eval()
        self.lam = float(max(0.0, lam))
        self.clip = float(max(0.0, clip))
        self.busy_ratio = float(busy_ratio)
        self.fleet_n = float(fleet_n)
        self.heuristic = bool(heuristic)

    def predict(
        self,
        *,
        d_pick: float,
        d_trip: float,
        path_cong: float = 0.0,
        dest_load: float = 0.0,
        unload_near: float = 0.0,
        urgent: bool = False,
    ) -> float:
        if self.heuristic:
            return float(
                np.clip(
                    self.lam
                    * heuristic_pace(
                        d_pick=d_pick,
                        d_trip=d_trip,
                        path_cong=path_cong,
                        dest_load=dest_load,
                        unload_near=unload_near,
                        urgent=urgent,
                    ),
                    0.0,
                    self.clip,
                )
            )
        f = pace_features(
            d_pick=d_pick,
            d_trip=d_trip,
            path_cong=path_cong,
            dest_load=dest_load,
            unload_near=unload_near,
            urgent=urgent,
            busy_ratio=self.busy_ratio,
            fleet_n=self.fleet_n,
        )
        x = torch.as_tensor(f, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            raw = float(self.net(x).item())
        return float(np.clip(self.lam * raw, 0.0, self.clip))

    def as_fn(self):
        def _fn(**kwargs) -> float:
            return self.predict(**kwargs)

        return _fn


def heuristic_pace(
    *,
    d_pick: float,
    d_trip: float,
    path_cong: float = 0.0,
    dest_load: float = 0.0,
    unload_near: float = 0.0,
    urgent: bool = False,
) -> float:
    """Fallback externality without a trained ckpt (rule PACE-lite)."""
    # Narrow/occupied approach + unload pile → expected wait on others.
    ext = 0.35 * float(path_cong) + 1.2 * float(dest_load) + 0.8 * float(unload_near)
    if not urgent:
        # Normals create more durable occupancy on shared throats.
        ext *= 1.15
    # Mild path-length exposure.
    ext += 0.05 * float(d_pick) + 0.02 * float(d_trip)
    return float(np.clip(ext, 0.0, EXT_CLIP))


def save_pace(net: PaceNet, path: Path | None = None, **meta) -> Path:
    path = Path(path or PACE_CKPT)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "meta": meta}, path)
    return path


def load_pace(
    path: Path | None = None, *, device: str = "cpu"
) -> Optional[PaceNet]:
    path = Path(path or PACE_CKPT)
    if not path.is_file():
        return None
    try:
        blob = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=device)
    sd = blob.get("state_dict") if isinstance(blob, dict) else None
    if sd is None:
        return None
    net = PaceNet()
    net.load_state_dict(sd)
    net.to(device)
    net.eval()
    return net


def resolve_pace_policy(*, device: str = "cpu") -> Optional[PacePolicy]:
    """Env GREED_PACE=1 enables; uses ckpt if present else heuristic."""
    v = str(os.environ.get("GREED_PACE", "0")).strip().lower()
    if v not in ("1", "true", "yes", "on"):
        return None
    try:
        lam = float(os.environ.get("GREED_PACE_LAMBDA", "1.0") or 1.0)
    except ValueError:
        lam = 1.0
    ckpt = str(os.environ.get("GREED_PACE_CKPT", "") or "").strip()
    path = Path(ckpt) if ckpt else PACE_CKPT
    net = load_pace(path, device=device)
    if net is None:
        return PacePolicy(device=device, lam=lam, heuristic=True)
    return PacePolicy(net, device=device, lam=lam)
