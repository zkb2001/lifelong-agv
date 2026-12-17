"""A+B control nets: DeferGate (A) + AttentionAssign (B) with pair distance bias.

AGV/task set encodings + true pairwise (d_pick/d_trip/cong/miss) bias.
No structural lex / MO-dominant residual.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn

from greed_coop_mcts.paths import CKPT

AB_CKPT = CKPT / "ab_ctrl_v1.pt"
GATE_DIM = 10
AGV_DIM = 6
TASK_DIM = 8
PAIR_DIM = 6


class DeferGateNet(nn.Module):
    """A: per-tick defer_normals + steal scalars."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(GATE_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 3),
        )

    def forward(self, ctx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if ctx.dim() == 1:
            ctx = ctx.unsqueeze(0)
        out = self.mlp(ctx)
        if out.dim() == 2 and out.shape[0] == 1:
            out = out.squeeze(0)
        return out[0], out[1], out[2]


class AttentionAssignNet(nn.Module):
    """B: set cross-attention + pairwise distance bias → score matrix."""

    def __init__(self, hidden: int = 96, n_heads: int = 4):
        super().__init__()
        self.hidden = int(hidden)
        self.agv_enc = nn.Sequential(
            nn.Linear(AGV_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.task_enc = nn.Sequential(
            nn.Linear(TASK_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.cross = nn.MultiheadAttention(hidden, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.pair_enc = nn.Sequential(
            nn.Linear(PAIR_DIM, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, hidden // 2),
        )
        self.score = nn.Sequential(
            nn.Linear(hidden * 2 + hidden // 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.value = nn.Sequential(
            nn.Linear(GATE_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def score_matrix(
        self,
        agv_x: torch.Tensor,
        task_x: torch.Tensor,
        pair_x: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return [n_agv, n_task] scores. pair_x optional [A,T,PAIR_DIM]."""
        a = int(agv_x.shape[0])
        t = int(task_x.shape[0])
        if a == 0 or t == 0:
            return torch.zeros(a, t, device=agv_x.device)
        ha = self.agv_enc(agv_x).unsqueeze(0)
        ht = self.task_enc(task_x).unsqueeze(0)
        attn, _ = self.cross(ha, ht, ht, need_weights=False)
        ha2 = self.norm(ha + attn).squeeze(0)
        ht2 = ht.squeeze(0)
        ha_exp = ha2.unsqueeze(1).expand(a, t, -1)
        ht_exp = ht2.unsqueeze(0).expand(a, t, -1)
        if pair_x is None:
            pair_x = torch.zeros(a, t, PAIR_DIM, device=agv_x.device, dtype=agv_x.dtype)
        pe = self.pair_enc(pair_x)
        cat = torch.cat([ha_exp, ht_exp, pe], dim=-1)
        return self.score(cat).squeeze(-1)

    def value_of(self, gate_ctx: torch.Tensor) -> torch.Tensor:
        if gate_ctx.dim() == 1:
            gate_ctx = gate_ctx.unsqueeze(0)
        return self.value(gate_ctx).squeeze()


class ABCtrlNet(nn.Module):
    """Bundled A+B."""

    arch = "ab_v2"

    def __init__(self, hidden: int = 96):
        super().__init__()
        self.gate = DeferGateNet(hidden=max(32, hidden // 2))
        self.assign = AttentionAssignNet(hidden=hidden)

    def defer_and_steal(self, ctx: torch.Tensor):
        return self.gate(ctx)

    def scores(
        self,
        agv_x: torch.Tensor,
        task_x: torch.Tensor,
        pair_x: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.assign.score_matrix(agv_x, task_x, pair_x)


def save_ab_ctrl(net: nn.Module, path: Path | None = None, **meta) -> Path:
    path = Path(path or AB_CKPT)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": net.state_dict(),
            "meta": {"arch": getattr(net, "arch", "ab_v2"), **meta},
            "kind": "ab_ctrl",
        },
        path,
    )
    return path


def load_ab_ctrl(path: Path | None = None, *, device: str = "cpu") -> Optional[ABCtrlNet]:
    candidates = []
    if path is not None:
        candidates.append(Path(path))
    candidates.append(AB_CKPT)
    for p in candidates:
        if p is not None and p.is_file():
            blob = torch.load(p, map_location=device, weights_only=False)
            sd = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
            net = ABCtrlNet().to(device)
            net.load_state_dict(sd, strict=False)
            net.eval()
            return net
    return None
