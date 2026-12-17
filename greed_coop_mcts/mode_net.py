"""ModeNet: episode-level regime classifier (control-plane AI)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from greed_coop_mcts.paths import CKPT

MODE_CKPT = CKPT / "mode_ctrl_v1.pt"
MODE_FEAT_DIM = 12
N_REGIMES = 5

# Discrete PureCtrl regimes — FleetAssign lex stays fixed.
REGIMES: List[Dict[str, Any]] = [
    {"id": 0, "name": "base", "env": {}},
    {
        "id": 1,
        "name": "steal_hard",
        "env": {"GREED_PURE_HARD_STEAL": "1"},
    },
    {
        "id": 2,
        "name": "mo15",
        "env": {"GREED_PURE_MO_AMP": "1.5", "GREED_PURE_MO_BASE": "1.5"},
    },
    {
        "id": 3,
        "name": "facn_dual",
        "env": {"GREED_FACN_DUAL": "1"},
    },
    {
        "id": 4,
        "name": "steal_mo15",
        "env": {
            "GREED_PURE_HARD_STEAL": "1",
            "GREED_PURE_MO_AMP": "1.5",
            "GREED_PURE_MO_BASE": "1.5",
        },
    },
]


def mode_feat_from_meta(meta: dict) -> np.ndarray:
    """Static map features for episode-start ModeNet."""
    n = float(meta.get("n_agvs") or meta.get("n") or 12)
    near = float(meta.get("near_pad_deg2") or meta.get("near") or 0)
    pack = float(meta.get("n_blocked_interior") or meta.get("pack") or 0)
    k_tbc = float(meta.get("k_tbc") or 6)
    dense = 1.0 if (meta.get("dense_maze") or near >= 75 or pack >= 110) else 0.0
    # Optional geometry hints if present on synth meta.
    grid = float(meta.get("grid") or 20)
    n_stations = float(meta.get("n_stations") or meta.get("n_dest") or 8)
    urg_frac = float(meta.get("urgent_frac") or 0.12)
    x = np.asarray(
        [
            n / 24.0,
            near / 150.0,
            pack / 200.0,
            k_tbc / 16.0,
            dense,
            min(1.0, (n - k_tbc) / max(1.0, n)),
            grid / 30.0,
            n_stations / 16.0,
            urg_frac,
            min(1.0, near / max(1.0, n * 10.0)),
            1.0 if n >= 14 else 0.0,
            1.0 if pack >= 150 else 0.0,
        ],
        dtype=np.float32,
    )
    assert x.shape == (MODE_FEAT_DIM,)
    return x


class ModeNet(nn.Module):
    arch = "mode_v1"

    def __init__(self, hidden: int = 64, n_regimes: int = N_REGIMES):
        super().__init__()
        self.n_regimes = int(n_regimes)
        self.mlp = nn.Sequential(
            nn.Linear(MODE_FEAT_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, self.n_regimes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return self.mlp(x)

    def predict_id(self, feat: np.ndarray) -> int:
        self.eval()
        with torch.no_grad():
            logits = self.forward(torch.as_tensor(feat, dtype=torch.float32))
            return int(torch.argmax(logits, dim=-1).item())


def save_mode_net(net: ModeNet, path: Path | None = None, **meta) -> Path:
    path = Path(path or MODE_CKPT)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": net.state_dict(),
            "meta": {"arch": getattr(net, "arch", "mode_v1"), **meta},
            "kind": "mode_ctrl",
            "n_regimes": int(net.n_regimes),
        },
        path,
    )
    return path


def load_mode_net(path: Path | None = None, *, device: str = "cpu") -> Optional[ModeNet]:
    candidates = []
    if path is not None:
        candidates.append(Path(path))
    candidates.append(MODE_CKPT)
    for p in candidates:
        if p is not None and p.is_file():
            blob = torch.load(p, map_location=device, weights_only=False)
            sd = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
            n_r = int(blob.get("n_regimes") or N_REGIMES) if isinstance(blob, dict) else N_REGIMES
            net = ModeNet(n_regimes=n_r).to(device)
            net.load_state_dict(sd, strict=False)
            net.eval()
            return net
    return None


def apply_regime(regime_id: int, *, facn_dual_ckpt: Optional[Path] = None) -> Dict[str, str]:
    """Apply regime env; return previous values for restore."""
    rid = int(max(0, min(N_REGIMES - 1, regime_id)))
    reg = REGIMES[rid]
    keys = [
        "GREED_PURE_HARD_STEAL",
        "GREED_PURE_MO_AMP",
        "GREED_PURE_MO_BASE",
        "GREED_FACN_DUAL",
        "GREED_FACN_CKPT",
        "GREED_MODE_ID",
    ]
    prev = {k: os.environ.get(k) for k in keys}
    # Clear regime knobs then set.
    for k in ("GREED_PURE_HARD_STEAL", "GREED_FACN_DUAL"):
        os.environ.pop(k, None)
    os.environ["GREED_PURE_MO_AMP"] = "1.0"
    os.environ["GREED_PURE_MO_BASE"] = "1.0"
    for k, v in reg.get("env", {}).items():
        os.environ[str(k)] = str(v)
    if rid == 3 or "GREED_FACN_DUAL" in reg.get("env", {}):
        dual = facn_dual_ckpt or (CKPT / "facn_k_dual_v1.pt")
        if Path(dual).is_file() and not os.environ.get("GREED_FACN_CKPT", "").strip():
            os.environ["GREED_FACN_CKPT"] = str(dual)
    os.environ["GREED_MODE_ID"] = str(rid)
    return prev


def restore_env(prev: Dict[str, Optional[str]]) -> None:
    for k, v in prev.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def resolve_mode_id(
    meta: dict,
    *,
    ckpt: Optional[str] = None,
    force_id: Optional[int] = None,
) -> Tuple[int, str]:
    """Pick regime id: force > ModeNet > base."""
    if force_id is not None:
        rid = int(max(0, min(N_REGIMES - 1, force_id)))
        return rid, "force"
    env_force = os.environ.get("GREED_MODE_ID", "").strip()
    if env_force.isdigit():
        rid = int(max(0, min(N_REGIMES - 1, int(env_force))))
        return rid, "env"
    path = Path(ckpt) if ckpt else (
        Path(os.environ["GREED_MODE_CKPT"])
        if os.environ.get("GREED_MODE_CKPT", "").strip()
        else MODE_CKPT
    )
    net = load_mode_net(path if path.is_file() else None)
    feat = mode_feat_from_meta(meta)
    if net is None:
        return 0, "default"
    return int(net.predict_id(feat)), "modenet"


def mode_ctrl_enabled() -> bool:
    return os.environ.get("GREED_MODE_CTRL", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
