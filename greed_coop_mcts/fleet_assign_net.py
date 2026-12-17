"""Pure-AI assign surface: FleetAssignNet + oracle-grade safe decoder.

Public API stays GREED_ASSIGN_PURE / FleetAssignPolicy (paper-visible AI).
Decoder priors mirror SLAOracle (miss gate, steal, DAD) and D-TP *features*
for Normal pairing — without routing mapd_shell back to rule match_claims.

Decoder: net residual re-ranks inside the zero/min-miss free band with structural lex at deploy.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from greed_coop_mcts.assign_net import PAIR_FEAT, PRI_FEAT, pair_features, priority_features
from greed_coop_mcts.paths import CKPT
from greed_coop_mcts.task_assign import (
    _pair_cost,
    dad_should_defer_normal,
    path_congestion,
    unload_near_count,
)
from greed_coop_mcts.urgent_tasks import claim_sort_key, is_urgent, parse_remaining_time

Cell = Tuple[int, int]
SPath = Callable[..., int]
PoseMap = Dict[str, Sequence]

FLEET_CKPT = CKPT / "fleet_assign_v1.pt"
FLEET_CKPT_V0 = CKPT / "fleet_assign_v0.pt"
FLEET_CKPT_V2 = CKPT / "fleet_assign_v2.pt"
FLEET_CKPT_V3 = CKPT / "fleet_assign_v3.pt"
FLEET_CKPT_V3_BEST = CKPT / "fleet_assign_v3_best_dual.pt"
FLEET_CKPT_V3_GATES = CKPT / "fleet_assign_v3_gates.pt"
IN_DIM = PAIR_FEAT + 2
GATE_CTX = 8  # urg, free, cong, busy, late, serial, slots, steal_pressure




def _eta(d_pick: float, d_trip: float) -> float:
    return 1.35 * (float(d_pick) + float(d_trip)) + 8.0


def _mo_terms(x: torch.Tensor) -> torch.Tensor:
    """Handwritten SLA+sim ranking prior (miss/eta/cong dominant)."""
    import os

    # GREED_PURE_MO_AMP>1 sharpens miss/slack for dual-timeout push.
    try:
        amp = float(os.environ.get("GREED_PURE_MO_AMP", "1") or 1)
    except ValueError:
        amp = 1.0
    amp = float(max(1.0, min(3.0, amp)))
    return (
        -10000.0 * amp * x[:, 6]
        - 400.0 * amp * x[:, 5]
        - 100.0 * x[:, 7]
        - 80.0 * x[:, 0]
        - 40.0 * x[:, 1]
        + 50.0 * x[:, 3]
        - 20.0 * x[:, 16]
        + 5.0 * x[:, 17]
        - 15.0 * x[:, 15]
    )


class FleetAssignNet(nn.Module):
    """v2 pair MLP + priority head. Cold-start dominated by MO residual."""

    arch = "v2"

    def __init__(self, hidden: int = 96):
        super().__init__()
        self.pair = nn.Sequential(
            nn.Linear(IN_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.pri = nn.Sequential(
            nn.Linear(PRI_FEAT, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )
        self.value = nn.Sequential(
            nn.Linear(IN_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        with torch.no_grad():
            for layer in self.pair:
                if isinstance(layer, nn.Linear):
                    layer.weight.mul_(0.01)
                    if layer.bias is not None:
                        layer.bias.zero_()
            self.pair[-1].weight.zero_()
            self.pair[-1].bias.zero_()
        self._mo_scale = nn.Parameter(torch.tensor(1.0))

    def score_pairs(self, x: torch.Tensor) -> torch.Tensor:
        raw = 0.05 * self.pair(x).squeeze(-1)
        if x.shape[-1] >= 18:
            return raw + self._mo_scale * _mo_terms(x)
        return raw

    def priority_boost(self, x: torch.Tensor) -> torch.Tensor:
        return self.pri(x).squeeze(-1)

    def value_of(self, x: torch.Tensor) -> torch.Tensor:
        return self.value(x.mean(dim=0, keepdim=True)).squeeze()


class FleetAssignNetV3(nn.Module):
    """Set-attention pair scorer + gated MO + sim head + regime scale."""

    arch = "v3"

    def __init__(self, hidden: int = 96, n_heads: int = 4):
        super().__init__()
        self.hidden = int(hidden)
        self.enc = nn.Sequential(
            nn.Linear(IN_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.attn1 = nn.MultiheadAttention(hidden, n_heads, batch_first=True)
        self.attn2 = nn.MultiheadAttention(hidden, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.score_head = nn.Linear(hidden, 1)
        self.sim_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )
        self.regime_mlp = nn.Sequential(
            nn.Linear(IN_DIM, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )
        self.pri = nn.Sequential(
            nn.Linear(PRI_FEAT, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )
        self.value = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        # Temporal/action gates: steal gain, steal budget, defer, residual amp.
        self.gate_mlp = nn.Sequential(
            nn.Linear(GATE_CTX, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 4),
        )
        # sigmoid(2)≈0.88 — MO still dominates at cold-start.
        self._mo_logit = nn.Parameter(torch.tensor(2.0))
        self._res_scale = nn.Parameter(torch.tensor(0.05))
        with torch.no_grad():
            self.score_head.weight.zero_()
            self.score_head.bias.zero_()
            for layer in self.sim_head:
                if isinstance(layer, nn.Linear):
                    layer.weight.mul_(0.01)
                    if layer.bias is not None:
                        layer.bias.zero_()
            self.sim_head[-1].weight.zero_()
            self.sim_head[-1].bias.zero_()
            # Init gates ≈ legacy heuristics: gain~4, maxSteal~2, defer~0, res~0.5.
            self.gate_mlp[-1].weight.zero_()
            self.gate_mlp[-1].bias.copy_(
                torch.tensor([0.0, 0.0, 0.0, 0.0])
            )

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc(x).unsqueeze(0)  # [1,N,H]
        a1, _ = self.attn1(h, h, h, need_weights=False)
        h = self.norm1(h + a1)
        a2, _ = self.attn2(h, h, h, need_weights=False)
        h = self.norm2(h + a2)
        return h.squeeze(0)  # [N,H]

    def score_pairs(
        self, x: torch.Tensor, *, residual_scale: float = 1.0
    ) -> torch.Tensor:
        h = self._encode(x)
        raw = self._res_scale * self.score_head(h).squeeze(-1)
        gate = torch.sigmoid(self._mo_logit)
        mo = _mo_terms(x) if x.shape[-1] >= 18 else torch.zeros_like(raw)
        # Regime: higher urgent/load features → allow larger residual.
        ctx = x.mean(dim=0, keepdim=True)
        reg = 0.5 + 0.5 * torch.tanh(self.regime_mlp(ctx)).squeeze()
        sim_pen = self.sim_head(h).squeeze(-1)
        rs = float(max(0.0, min(1.0, residual_scale)))
        # Higher predicted Δsim → lower score (prefer lean makespan).
        return raw * reg * rs + gate * mo - 0.15 * sim_pen * rs

    def decide_gates(self, ctx: torch.Tensor) -> dict:
        """Map fleet context → steal/defer/residual controls.

        Easy lock: few urgents + ample free AGVs → residual off, no steal.
        """
        if ctx.dim() == 1:
            ctx = ctx.unsqueeze(0)
        logits = self.gate_mlp(ctx).squeeze(0)
        urg = float(ctx.squeeze(0)[0].item())
        free = float(ctx.squeeze(0)[1].item())
        easy = urg < 0.12 and free > 0.45
        hard = urg > 0.35
        steal_gain = 2.0 + 4.0 * torch.sigmoid(logits[0])  # 2..6
        # 1..3 steals/tick
        steal_max_f = 1.0 + 2.0 * torch.sigmoid(logits[1])
        defer_bias = torch.tanh(logits[2])  # >0 → more defer normals
        res_amp = torch.sigmoid(logits[3])
        import os

        _pure = os.environ.get("GREED_PURE_CTRL", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        if easy:
            # Lock residual/steals only — never force DAD defer (starves Normals).
            steal_gain = torch.tensor(9.0, device=logits.device)
            steal_max_f = torch.tensor(0.0, device=logits.device)
            defer_bias = torch.tensor(0.0, device=logits.device)
            res_amp = torch.tensor(0.0, device=logits.device)
        elif hard:
            # Hard: allow cheaper steals + fuller residual by default.
            steal_gain = torch.clamp(steal_gain - 1.0, min=1.5)
            steal_max_f = torch.clamp(steal_max_f + 0.5, max=3.0)
            res_amp = torch.clamp(res_amp + 0.25, max=1.0)
            _hard_steal = os.environ.get("GREED_PURE_HARD_STEAL", "").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            # PureCtrl: mild default steal push on hard ticks (timeout-first).
            # GREED_PURE_HARD_STEAL=1 strengthens further; =0/off disables mild too.
            _steal_off = os.environ.get("GREED_PURE_HARD_STEAL", "").strip().lower() in (
                "0",
                "false",
                "no",
                "off",
            )
            if _pure and not _steal_off:
                steal_max_f = torch.clamp(steal_max_f + 0.5, max=4.0)
                steal_gain = torch.clamp(steal_gain - 0.35, min=1.3)
                defer_bias = torch.clamp(defer_bias + 0.25, max=1.0)
            if _hard_steal:
                steal_max_f = torch.clamp(steal_max_f + 0.75, max=4.0)
                steal_gain = torch.clamp(steal_gain - 0.5, min=1.2)
        _steal_cap = 4 if hard else 3
        return {
            "steal_gain": float(steal_gain.item()),
            "steal_max": int(max(0, min(_steal_cap, round(float(steal_max_f.item()))))),
            "defer_bias": float(defer_bias.item()),
            "residual_scale": float(res_amp.item()),
            "easy": bool(easy),
            "hard": bool(hard),
        }

    def priority_boost(self, x: torch.Tensor) -> torch.Tensor:
        return self.pri(x).squeeze(-1)

    def value_of(self, x: torch.Tensor) -> torch.Tensor:
        h = self._encode(x)
        return self.value(h.mean(dim=0, keepdim=True)).squeeze()


def make_fleet_net(arch: str = "v3", **kw) -> nn.Module:
    a = str(arch or "v3").lower()
    if a in ("v2", "mlp"):
        return FleetAssignNet(**kw)
    return FleetAssignNetV3(**kw)


@dataclass
class FleetStep:
    feats: np.ndarray
    action: int
    log_prob: float
    entropy: float
    dense_r: float = 0.0
    kind: str = "pair"


@dataclass
class FleetRollout:
    steps: List[FleetStep] = field(default_factory=list)
    episode_r: float = 0.0


@dataclass
class _Row:
    agv: str
    miss: float
    eta: float
    d_pick: float
    d_trip: float
    cong: float
    near: float
    dest_load: float
    feat: np.ndarray
    steal: bool
    cost: float = 0.0


class FleetAssignPolicy:
    """Pure AI matcher with oracle-grade structural gates."""

    pure_ai = True
    imitate_rule = False

    def __init__(
        self,
        net: Optional[nn.Module] = None,
        *,
        device: str = "cpu",
        temperature: float = 1.0,
        explore: bool = False,
        record: bool = False,
    ):
        import os

        self.device = device
        self.net = (net or make_fleet_net("v3")).to(device)
        self.temperature = float(max(1e-3, temperature))
        self.explore = bool(explore)
        self.record = bool(record)
        # Default OFF until assign is stable (Step 4).
        _meet = str(os.environ.get("GREED_PURE_MEET", "0")).strip().lower()
        self.boost_meeting = _meet in ("1", "true", "yes", "on")
        # Per-step top-K softmax sample inside band (1 = greedy/lex).
        try:
            self.step_k = max(1, int(os.environ.get("GREED_PURE_STEP_K", "1") or 1))
        except ValueError:
            self.step_k = 1
        self.rollout = FleetRollout()
        self.n_decisions = 0
        self.n_steals = 0
        self._tick_gates: dict = {
            "steal_gain": 4.0,
            "steal_max": 2,
            "defer_bias": 0.0,
            "residual_scale": 1.0,
            "easy": False,
            "hard": False,
        }

    def reset_rollout(self) -> None:
        self.rollout = FleetRollout()

    def _gates_from_state(
        self,
        *,
        n_urg: int,
        n_free: int,
        n_agv: int,
        mean_cong: float,
        busy_ratio: float,
        frac_late: float,
        serial_mode: bool,
        slots: int,
    ) -> dict:
        ctx = torch.tensor(
            [
                min(1.0, n_urg / 10.0),
                min(1.0, n_free / max(1, n_agv)),
                min(1.0, mean_cong / 20.0),
                float(busy_ratio),
                float(frac_late),
                1.0 if serial_mode else 0.0,
                min(1.0, slots / 6.0),
                min(1.0, n_urg / max(1.0, float(n_free + 1))),
            ],
            dtype=torch.float32,
            device=self.device,
        )
        if hasattr(self.net, "decide_gates"):
            return self.net.decide_gates(ctx)
        # v2 fallback: heuristic regime lock only.
        easy = n_urg <= 1 and n_free >= max(2, n_agv // 2)
        hard = n_urg >= 4
        return {
            "steal_gain": 9.0 if easy else (2.5 if hard else 4.0),
            "steal_max": 0 if easy else (3 if hard else 2),
            "defer_bias": 1.0 if easy else (-0.3 if hard else 0.0),
            "residual_scale": 0.0 if easy else (1.0 if hard else 0.6),
            "easy": easy,
            "hard": hard,
        }

    def _build_row(
        self,
        agv: str,
        *,
        task: dict,
        door: Cell,
        dest: str,
        pose: PoseMap,
        spath: SPath,
        drops: Dict[str, Cell],
        blk: Set[Cell],
        occ: Set[Cell],
        conflict_heat,
        pads_map,
        load: Counter,
        now: int,
        release_t: int,
        slack: float,
        n_pool: int,
        n_urg: int,
        slots: int,
        steal: bool,
        busy_ratio: float = 0.0,
    ) -> _Row:
        a = pose[agv][:2]
        a_c = (int(a[0]), int(a[1]))
        door_c = (int(door[0]), int(door[1]))
        dproxy = drops[dest] if dest in drops else door
        dproxy_c = (int(dproxy[0]), int(dproxy[1]))
        d_pick = float(spath(a, door))
        d_trip = float(spath(door, dproxy))
        cong = (
            path_congestion(
                a_c,
                door_c,
                blocked=blk,
                occupied=occ - {a_c},
                conflict_heat=conflict_heat,
            )
            if blk
            else 0.0
        )
        cong_trip = (
            path_congestion(
                door_c,
                dproxy_c,
                blocked=blk,
                occupied=occ - {a_c},
                conflict_heat=conflict_heat,
            )
            if blk and is_urgent(task)
            else 0.0
        )
        near = float(
            unload_near_count(dest, pose=pose, unload_pads=pads_map)
            if dest and pads_map
            else 0.0
        )
        dl = float(load.get(dest, 0))
        eta = _eta(d_pick, d_trip)
        miss = max(0.0, eta - max(0.0, slack))
        cost = _pair_cost(
            task=task,
            d_pick=d_pick,
            d_trip=d_trip,
            dest_load=dl,
            now=int(now),
            release_t=int(release_t),
            path_cong_pick=cong,
            path_cong_trip=cong_trip,
            unload_near=near,
        )
        feat = pair_features(
            task=task,
            d_pick=d_pick,
            d_trip=d_trip,
            dest_load=dl,
            now=int(now),
            release_t=int(release_t),
            n_free=int(n_pool),
            n_cand=1,
            n_urg=int(n_urg),
            busy_ratio=float(busy_ratio),
            slots=int(slots),
            is_steal=1.0 if steal else 0.0,
            path_cong=float(cong),
            unload_near=near,
        )
        extra = np.asarray(
            [1.0 if steal else 0.0, 0.0 if steal else 1.0], dtype=np.float32
        )
        full = np.concatenate([feat, extra], axis=0)
        return _Row(
            agv=str(agv),
            miss=float(miss),
            eta=float(eta),
            d_pick=float(d_pick),
            d_trip=float(d_trip),
            cong=float(cong),
            near=near,
            dest_load=dl,
            feat=full,
            steal=bool(steal),
            cost=float(cost),
        )

    def _pick_in_band(self, band: List[_Row]) -> _Row:
        """Net residual inside structural band; greedy = lex SLA+sim."""
        if len(band) == 1:
            return band[0]
        feats = np.stack([r.feat for r in band]).astype(np.float32)
        x = torch.as_tensor(feats, dtype=torch.float32, device=self.device)
        self.net.eval()
        with torch.no_grad():
            rs = float(self._tick_gates.get("residual_scale", 1.0))
            try:
                logits = self.net.score_pairs(x, residual_scale=rs)
            except TypeError:
                logits = self.net.score_pairs(x)
        use_stoch = self.explore or self.step_k > 1
        if use_stoch:
            k = min(int(self.step_k) if self.step_k > 1 else len(band), len(band))
            if k < len(band) and not self.explore:
                topv, topi = torch.topk(logits, k=k, dim=0)
                mask = torch.full_like(logits, -1e9)
                mask.scatter_(0, topi, topv)
                probs = F.softmax(mask / self.temperature, dim=0)
            else:
                probs = F.softmax(logits / self.temperature, dim=0)
            dist = torch.distributions.Categorical(probs=probs)
            idx = int(dist.sample().item())
            log_p = float(dist.log_prob(torch.tensor(idx, device=self.device)).item())
            ent = float(dist.entropy().item())
        else:
            # Structural lex first; tiny net break ties (oracle-compatible).
            keys = []
            for i, r in enumerate(band):
                keys.append(
                    (
                        float(r.miss),
                        float(r.eta) + 0.25 * float(r.cong),
                        float(r.d_pick),
                        -float(logits[i].item()),
                        r.agv,
                    )
                )
            idx = int(min(range(len(keys)), key=lambda i: keys[i]))
            log_p, ent = 0.0, 0.0
        if self.record:
            self.rollout.steps.append(
                FleetStep(feats=feats.copy(), action=idx, log_prob=log_p, entropy=ent)
            )
        return band[idx]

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
        approach_station: Optional[Dict[str, str]] = None,
        blocked: Optional[Set[Cell]] = None,
        occupied: Optional[Set[Cell]] = None,
        conflict_heat=None,
        unload_pads: Optional[Dict[str, Sequence[Cell]]] = None,
        n_urg_queued: int = 0,
        serial_mode: bool = False,
        **_kw,
    ) -> List[Tuple[str, str, dict]]:
        busy_r = float(busy_ratio or 0.0)
        del n_urg_queued
        if not candidates:
            return []
        assigned = dict(assigned or {})
        approach = dict(approach_station or {})
        drops = dict(dropoffs or {})
        blk: Set[Cell] = set(blocked or ())
        occ: Set[Cell] = set(occupied or ())
        pads_map = dict(unload_pads or {})
        load = Counter(dest_load)
        free = [a for a in free_agvs if a in pose]

        hidden_urg = []
        open_cands = []
        for row in candidates:
            st, task, door, dest = row
            if is_urgent(task) and st in approach:
                hidden_urg.append(row)
            else:
                open_cands.append(row)

        out: List[Tuple[str, str, dict]] = []
        used_agv: Set[str] = set()
        used_st: Set[str] = set()

        # Same-pad preemption.
        for st, task, door, dest in hidden_urg:
            agv = approach.get(st)
            if not agv or agv in used_agv:
                continue
            cur = assigned.get(agv) or {}
            if is_urgent(cur):
                continue
            out.append((agv, st, dict(task)))
            used_agv.add(agv)
            used_st.add(st)
            self.n_steals += 1
            self.n_decisions += 1
            if dest:
                load[dest] += 1

        urg_open = [c for c in open_cands if is_urgent(c[1]) and c[0] not in used_st]
        urg_open.sort(
            key=lambda row: claim_sort_key(
                row[1], row[0], now=int(now), release_t=int(release_t)
            )
        )
        n_urg_open = len(urg_open)
        n_steal_tick = 0
        # Rough congestion / lateness for gate context (no path scan yet).
        self._tick_gates = self._gates_from_state(
            n_urg=n_urg_open,
            n_free=len(free),
            n_agv=max(1, len(pose)),
            mean_cong=0.0,
            busy_ratio=busy_r,
            frac_late=0.0,
            serial_mode=bool(serial_mode),
            slots=int(slots),
        )
        steal_budget = int(self._tick_gates.get("steal_max", 2))
        steal_gain_need = float(self._tick_gates.get("steal_gain", 4.0))

        def _free_slots_left() -> int:
            n_free_out = sum(1 for a, _, _ in out if a in free)
            return max(0, int(slots) - int(n_free_out))

        for st, task, door, dest in urg_open:
            if st in used_st or (serial_mode and out):
                continue
            rt = parse_remaining_time(task.get("remaining_time"))
            slack = (
                float(int(release_t) + int(rt) - int(now))
                if rt is not None
                else 1e9
            )
            pool_free = [a for a in free if a not in used_agv]
            stealable = []
            if n_steal_tick < steal_budget:
                stealable = [
                    n
                    for n, t in assigned.items()
                    if n not in used_agv and n in pose and not is_urgent(t)
                ]
            if not pool_free and not stealable:
                continue
            rows = [
                self._build_row(
                    name,
                    task=task,
                    door=door,
                    dest=dest,
                    pose=pose,
                    spath=spath,
                    drops=drops,
                    blk=blk,
                    occ=occ,
                    conflict_heat=conflict_heat,
                    pads_map=pads_map,
                    load=load,
                    now=int(now),
                    release_t=int(release_t),
                    slack=slack,
                    n_pool=len(pool_free) + len(stealable),
                    n_urg=n_urg_open,
                    slots=max(1, _free_slots_left()),
                    steal=name in stealable,
                )
                for name in list(pool_free) + list(stealable)
            ]
            if not rows:
                continue
            free_rows = [r for r in rows if not r.steal]
            soonest = (
                min(free_rows, key=lambda r: (r.eta, r.d_pick, r.agv))
                if free_rows
                else None
            )
            late = soonest is None or soonest.miss > 1e-6
            if late:
                rows.sort(
                    key=lambda r: (
                        r.miss,
                        r.eta,
                        r.d_pick,
                        1 if r.steal else 0,
                        r.agv,
                    )
                )
                band_src = rows
                feas = [r for r in band_src if not r.steal] or band_src
                best_free_miss = min(r.miss for r in feas)
                rank_rows = [r for r in feas if r.miss <= best_free_miss + 20.0]
                best = band_src[0]
                stole = bool(best.steal)
                if rank_rows and not stole:
                    picked = self._pick_in_band(rank_rows)
                    best = picked
                    stole = bool(best.steal)
            else:
                soon_eta = float(soonest.eta)
                rows = [
                    r
                    for r in rows
                    if r.miss <= 1e-6 and r.eta <= soon_eta + 15.0
                ] or list(free_rows)
                rows.sort(
                    key=lambda r: (
                        r.eta + 0.25 * r.cong,
                        r.d_pick,
                        1 if r.steal else 0,
                        r.agv,
                    )
                )
                band_src = rows
                feas = [r for r in band_src if not r.steal] or band_src
                best_free_miss = min(r.miss for r in feas)
                rank_rows = [r for r in feas if r.miss <= best_free_miss + 20.0]
                best = band_src[0]
                stole = bool(best.steal)
                if rank_rows and not stole:
                    picked = self._pick_in_band(rank_rows)
                    best = picked
                    stole = bool(best.steal)
            if stole:
                free_picks = [r.d_pick for r in band_src if not r.steal]
                best_free_dp = min(free_picks) if free_picks else None
                gain = (
                    1e9
                    if best_free_dp is None
                    else float(best_free_dp) - float(best.d_pick)
                )
                if gain < steal_gain_need:
                    continue
            elif _free_slots_left() <= 0:
                continue
            out.append((best.agv, st, dict(task)))
            used_agv.add(best.agv)
            used_st.add(st)
            self.n_decisions += 1
            if stole:
                n_steal_tick += 1
                self.n_steals += 1
            if dest:
                load[dest] += 1

        # DAD-θ capacity: defer Normals when throat busy + large slack.
        defer = dad_should_defer_normal(
            urgent_cands=[c for c in urg_open if c[0] not in used_st],
            free_agvs=[a for a in free if a not in used_agv],
            pose=pose,
            spath=spath,
            now=int(now),
            release_t=int(release_t),
            conflict_heat=conflict_heat,
            blocked=blk,
            occupied=occ,
            serial_mode=bool(serial_mode),
        )
        # Defer bias: only relax DAD when strongly negative (never force-starve).
        defer_bias = float(self._tick_gates.get("defer_bias", 0.0))
        if defer and defer_bias < -0.45 and not serial_mode:
            defer = False
        free_left = [a for a in free if a not in used_agv]
        n_free_out = sum(1 for a, _, _ in out if a in free)
        claim_slots = 1 if serial_mode else max(0, int(slots) - int(n_free_out))
        if claim_slots > 0 and free_left and open_cands and not defer:
            # Normal / remaining Urgent via D-TP feature cost (not match_claims).
            rem = [
                c
                for c in open_cands
                if c[0] not in used_st
            ]
            # Urgents first then Normals (stable throughput).
            rem_u = [c for c in rem if is_urgent(c[1])]
            rem_n = [c for c in rem if not is_urgent(c[1])]
            ordered = rem_u + rem_n
            remaining = list(free_left)
            for st, task, door, dest in ordered:
                if len([1 for a, _, _ in out if a in free]) >= int(slots):
                    break
                if not remaining or st in used_st:
                    continue
                if serial_mode and out:
                    break
                rt = parse_remaining_time(task.get("remaining_time"))
                slack = (
                    float(int(release_t) + int(rt) - int(now))
                    if rt is not None
                    else 1e9
                )
                cand_rows = [
                    self._build_row(
                        name,
                        task=task,
                        door=door,
                        dest=dest,
                        pose=pose,
                        spath=spath,
                        drops=drops,
                        blk=blk,
                        occ=occ,
                        conflict_heat=conflict_heat,
                        pads_map=pads_map,
                        load=load,
                        now=int(now),
                        release_t=int(release_t),
                        slack=slack,
                        n_pool=len(remaining),
                        n_urg=n_urg_open,
                        slots=claim_slots,
                        steal=False,
                    )
                    for name in remaining
                ]
                if not cand_rows:
                    continue
                # D-TP feature cost primary; net residual as tie-break.
                cand_rows.sort(key=lambda r: (r.cost, r.eta, r.d_pick, r.agv))
                band = cand_rows[: min(4, len(cand_rows))]
                best_c = band[0].cost
                band = [r for r in cand_rows if r.cost <= best_c + 8.0] or band
                chosen = self._pick_in_band(band)
                out.append((chosen.agv, st, dict(task)))
                used_agv.add(chosen.agv)
                used_st.add(st)
                remaining = [a for a in remaining if a != chosen.agv]
                self.n_decisions += 1
                if dest:
                    load[dest] += 1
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
            raw = float(self.net.priority_boost(x).item())
        miss = float(max(0.0, f[3]))
        # Stay below loaded floor (1e6): max ~2e5 on assigned band.
        return float(np.clip(raw + 1.0 * miss, 0.0, 3.5) * 4.0e4)


def save_fleet_policy(net: nn.Module, path: Path | None = None, **meta) -> Path:
    arch = str(getattr(net, "arch", meta.get("arch", "v3")))
    meta = dict(meta)
    meta["arch"] = arch
    default = FLEET_CKPT_V3 if arch == "v3" else FLEET_CKPT_V2
    path = Path(path or default)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "meta": meta, "kind": "fleet"}, path)
    return path


def _detect_arch(blob: dict, sd: dict) -> str:
    meta = blob.get("meta") if isinstance(blob, dict) else None
    if isinstance(meta, dict) and meta.get("arch"):
        return str(meta["arch"])
    if any(k.startswith("attn1.") or k.startswith("enc.") for k in sd):
        return "v3"
    return "v2"


def load_fleet_policy(
    path: Path | None = None, *, device: str = "cpu"
) -> Optional[nn.Module]:
    candidates = []
    if path is not None:
        candidates.append(Path(path))
    candidates.extend([FLEET_CKPT_V3, FLEET_CKPT_V2, FLEET_CKPT, FLEET_CKPT_V0])
    for p in candidates:
        if p is not None and p.is_file():
            blob = torch.load(p, map_location=device, weights_only=False)
            sd = (
                blob["state_dict"]
                if isinstance(blob, dict) and "state_dict" in blob
                else blob
            )
            arch = _detect_arch(blob if isinstance(blob, dict) else {}, sd)
            net = make_fleet_net(arch).to(device)
            try:
                net.load_state_dict(sd)
            except RuntimeError:
                net.load_state_dict(sd, strict=False)
            net.eval()
            return net
    return None
