"""SerialNet — learned serial ON/OFF + lead preference for Pure AI control."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from greed_coop_mcts.fleet_ctrl_obs import CTRL_OBS_DIM
from greed_coop_mcts.paths import CKPT

SERIAL_CKPT = CKPT / "serial_net_v1.pt"
ARCH = "serial_v1"
HIDDEN = 64


class SerialNet(nn.Module):
    """Binary ON logit + soft lead score over agent slots (max 24)."""

    def __init__(self, obs_dim: int = CTRL_OBS_DIM, hidden: int = HIDDEN, n_lead: int = 24):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.hidden = int(hidden)
        self.n_lead = int(n_lead)
        self.trunk = nn.Sequential(
            nn.Linear(self.obs_dim, self.hidden),
            nn.GELU(),
            nn.Linear(self.hidden, self.hidden),
            nn.GELU(),
        )
        self.on_head = nn.Linear(self.hidden, 1)
        self.lead_head = nn.Linear(self.hidden, self.n_lead)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        return self.on_head(h).squeeze(-1), self.lead_head(h)


def save_serial(net: SerialNet, path: Path | None = None, **meta) -> Path:
    path = Path(path or SERIAL_CKPT)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(meta)
    meta.setdefault("arch", ARCH)
    meta.setdefault("obs_dim", int(net.obs_dim))
    meta.setdefault("hidden", int(net.hidden))
    meta.setdefault("n_lead", int(net.n_lead))
    torch.save({"state_dict": net.state_dict(), "meta": meta}, path)
    return path


def load_serial(path: Path | None = None, *, device: str = "cpu") -> Optional[SerialNet]:
    import os

    env_p = os.environ.get("GREED_SERIAL_CKPT", "").strip()
    if path is None and env_p:
        path = Path(env_p)
    path = Path(path or SERIAL_CKPT)
    if not path.is_file():
        return None
    blob = torch.load(path, map_location=device, weights_only=False)
    meta = blob.get("meta") or {}
    net = SerialNet(
        obs_dim=int(meta.get("obs_dim", CTRL_OBS_DIM)),
        hidden=int(meta.get("hidden", HIDDEN)),
        n_lead=int(meta.get("n_lead", 24)),
    ).to(device)
    net.load_state_dict(blob["state_dict"])
    net.eval()
    return net


@dataclass
class SerialController:
    """Runtime SerialNet: sticky ON/OFF with cool-down and confidence gate."""

    net: Optional[SerialNet] = None
    device: str = "cpu"
    enabled: bool = True
    # Decision hysteresis
    # Heuristic-fire sites use on_thresh_fire (easier allow); free decide uses on_thresh.
    on_thresh: float = 0.55
    on_thresh_fire: float = 0.28
    off_thresh: float = 0.22
    period: int = 25
    cool_after_off: int = 80
    last_decide_t: int = -10_000
    cool_until: int = 0
    want_on: bool = False
    lead_slot: int = 0
    n_neural: int = 0
    n_skips: int = 0
    last_p_on: float = 0.0

    @classmethod
    def maybe_load(
        cls,
        *,
        device: str = "cpu",
        enabled: bool = True,
    ) -> "SerialController":
        net = load_serial(device=device) if enabled else None
        return cls(net=net, device=device, enabled=bool(enabled and net is not None))

    def decide(
        self,
        obs: np.ndarray,
        *,
        t: int,
        n_agents: int,
        force_heuristic_on: bool = False,
        heuristic_fire: bool = False,
    ) -> Tuple[bool, int]:
        """Return (want_serial_on, lead_slot). lead_slot in [0, n_agents)."""
        if not self.enabled or self.net is None:
            self.n_skips += 1
            return bool(force_heuristic_on), 0
        if int(t) < int(self.cool_until) and not heuristic_fire:
            self.n_skips += 1
            return self.want_on, self.lead_slot
        if (
            int(t) - int(self.last_decide_t) < int(self.period)
            and not force_heuristic_on
            and not heuristic_fire
        ):
            self.n_skips += 1
            return self.want_on, self.lead_slot

        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            on_logit, lead_logits = self.net(x)
            p = float(torch.sigmoid(on_logit[0]).item())
            n = max(1, min(int(n_agents), int(self.net.n_lead)))
            lead = int(torch.argmax(lead_logits[0, :n]).item())
        self.last_p_on = p
        self.last_decide_t = int(t)
        self.n_neural += 1

        thr = float(self.on_thresh_fire if heuristic_fire else self.on_thresh)
        # Late remaining strongly favors allowing heuristic serial.
        rem = float(obs[1]) if len(obs) > 1 else 1.0
        if heuristic_fire and rem < 0.12:
            thr = min(thr, 0.25)

        if self.want_on:
            if p < self.off_thresh and not force_heuristic_on and not heuristic_fire:
                self.want_on = False
                self.cool_until = int(t) + int(self.cool_after_off)
        else:
            if p >= thr or force_heuristic_on:
                self.want_on = True
                self.lead_slot = lead
        if self.want_on:
            self.lead_slot = lead
        return self.want_on, self.lead_slot


def init_serial_prior(net: SerialNet) -> SerialNet:
    """Bias ON head toward stall/endgame axes (obs[6], obs[1], obs[14])."""
    with torch.no_grad():
        # Last linear of trunk ≈ identity-ish; set on_head to look at stall features.
        w = net.on_head.weight  # [1, H]
        w.zero_()
        b = net.on_head.bias
        b.fill_(-1.0)  # prefer OFF until evidence
        # Approximate: after trunk, encourage positive response via bias shift
        # when training starts from heuristic labels.
    return net
