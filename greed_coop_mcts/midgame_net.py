"""Midgame v4: joint Stage + horizon endpoint (WAIT/goal candidates) → PathCommit.

Replaces per-tick 5-way and v3 GRU×12. Network picks stage-aligned candidate
endpoint + wait_k; decoder (plan_committed / BFS) fills H-step commits.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from greed_coop_mcts.glocal_rh import PathCommit
from greed_coop_mcts.paths import CKPT
from greed_coop_mcts.rule_obs import GRID, LEGAL_MIN, Pose, bfs_field, in_arena
from greed_coop_mcts.stage_net import (
    CAND_FEAT,
    KIND_APP_A,
    KIND_APP_B,
    KIND_CLEAR,
    KIND_FINAL,
    StageChoice,
    _agent_feat,
    _cand_feat,
    build_candidates,
    region_id,
)
from greed_coop_mcts.stage_protocol import StageRole

Cell = Tuple[int, int]

MIDGAME_CKPT = CKPT / "midgame_v4_stage.pt"
MID_ARCH = "mid_v4_stage"
MAP_SIZE = 20
GRID_CHANNELS = 6
# Candidates: WAIT + StageNet's FINAL/APP_A/APP_B/CLEAR
N_JOINT_CAND = 5
KIND_WAIT = -1
WAIT_K_OPTS = (0, 1, 2, 4)
N_WAIT_K = len(WAIT_K_OPTS)
AGENT_FEAT_V4 = 12
DEFAULT_H = 12


def midgame_enabled() -> bool:
    return str(os.environ.get("GREED_MIDGAME", "")).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def midgame_horizon() -> int:
    return int(os.environ.get("GREED_MIDGAME_H", str(DEFAULT_H)) or DEFAULT_H)


def _xy_to_ij(cell: Cell) -> Optional[Tuple[int, int]]:
    x, y = int(cell[0]), int(cell[1])
    if not (LEGAL_MIN <= x <= MAP_SIZE and LEGAL_MIN <= y <= MAP_SIZE):
        return None
    return y - LEGAL_MIN, x - LEGAL_MIN


def _manh(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def build_shared_grid(
    *,
    blocked: Set[Cell],
    agent_cells: Sequence[Cell],
    pickups: Sequence[Cell],
    dropoffs: Sequence[Cell],
) -> np.ndarray:
    g = np.zeros((4, MAP_SIZE, MAP_SIZE), dtype=np.float32)
    for c in blocked:
        ij = _xy_to_ij(c)
        if ij is not None:
            g[0, ij[0], ij[1]] = 1.0
    for c in agent_cells:
        ij = _xy_to_ij(c)
        if ij is not None:
            g[1, ij[0], ij[1]] = 1.0
    for c in dropoffs:
        ij = _xy_to_ij(c)
        if ij is not None:
            g[2, ij[0], ij[1]] = 1.0
    for c in pickups:
        ij = _xy_to_ij(c)
        if ij is not None:
            g[3, ij[0], ij[1]] = 1.0
    return g


def build_agent_grid(shared: np.ndarray, *, ego: Cell, goal: Cell) -> np.ndarray:
    out = np.zeros((GRID_CHANNELS, MAP_SIZE, MAP_SIZE), dtype=np.float32)
    out[:4] = shared
    ij = _xy_to_ij(ego)
    if ij is not None:
        out[4, ij[0], ij[1]] = 1.0
        out[1, ij[0], ij[1]] = 0.0
    gj = _xy_to_ij(goal)
    if gj is not None:
        out[5, gj[0], gj[1]] = 1.0
    return out


def build_joint_candidates(
    *,
    cur: Cell,
    final: Cell,
    path: Sequence[Cell],
    blocked: Set[Cell],
    stay_penalty: Optional[np.ndarray],
    occupied: Set[Cell],
) -> List[Tuple[int, Cell]]:
    """WAIT + StageNet candidates (FINAL/APP/CLEAR), length N_JOINT_CAND."""
    stage = build_candidates(
        cur=cur,
        final=final,
        path=path,
        blocked=blocked,
        stay_penalty=stay_penalty,
        occupied=occupied,
    )
    out: List[Tuple[int, Cell]] = [(KIND_WAIT, cur)]
    out.extend(stage[:4])
    while len(out) < N_JOINT_CAND:
        out.append((KIND_FINAL, final))
    return out[:N_JOINT_CAND]


def _agent_feat_v4(
    *,
    cur: Cell,
    final: Cell,
    loaded: bool,
    assigned: bool,
    streak: int,
    region_occ: float,
    heat: float,
    urgent: bool,
    done_frac: float,
    remaining: int,
    stall: int,
) -> np.ndarray:
    base = _agent_feat(
        cur=cur,
        final=final,
        loaded=loaded,
        assigned=assigned,
        streak=streak,
        region_occ=region_occ,
        heat=heat,
        urgent=urgent,
    )
    extra = np.asarray(
        [
            float(done_frac),
            min(1.0, float(remaining) / 100.0),
            min(1.0, float(stall) / 100.0),
            1.0 if urgent else 0.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate([base, extra], axis=0)


def _cand_feat_v4(
    *,
    cur: Cell,
    final: Cell,
    kind: int,
    cell: Cell,
    stay_penalty: Optional[np.ndarray],
    occupied: Set[Cell],
    edge_cost: float,
    region_occ: float,
) -> np.ndarray:
    if kind == KIND_WAIT:
        kind_for_feat = KIND_CLEAR  # placeholder numeric
        feat = _cand_feat(
            cur=cur,
            final=final,
            kind=kind_for_feat,
            cell=cell,
            stay_penalty=stay_penalty,
            occupied=occupied,
            edge_cost=edge_cost,
            region_occ=region_occ,
        )
        feat = feat.copy()
        feat[4] = -0.25  # wait marker
        feat[5] = 0.0
        feat[6] = 0.0
        return feat
    return _cand_feat(
        cur=cur,
        final=final,
        kind=kind,
        cell=cell,
        stay_penalty=stay_penalty,
        occupied=occupied,
        edge_cost=edge_cost,
        region_occ=region_occ,
    )


def match_meet_endpoint_id(
    cands: Sequence[Tuple[int, Cell]],
    meet_choice: Optional[StageChoice],
) -> int:
    """Map StageNet raw choice → joint candidate index (legacy helper)."""
    if not cands:
        return 0
    if meet_choice is None:
        for i, (k, _) in enumerate(cands):
            if k == KIND_FINAL:
                return int(i)
        return min(1, len(cands) - 1)
    kind = int(meet_choice.kind)
    cell = meet_choice.cell
    for i, (k, c) in enumerate(cands):
        if k == kind and c == cell:
            return int(i)
    for i, (k, _) in enumerate(cands):
        if k == kind:
            return int(i)
    for i, (k, c) in enumerate(cands):
        if k != KIND_WAIT and c == cell:
            return int(i)
    for i, (k, _) in enumerate(cands):
        if k == KIND_FINAL:
            return int(i)
    return min(1, len(cands) - 1)


def _nearest_wait_k_id(wait_raw: int) -> int:
    w = int(max(0, wait_raw))
    best_i = 0
    best_d = 10**9
    for i, opt in enumerate(WAIT_K_OPTS):
        d = abs(int(opt) - w)
        if d < best_d:
            best_d = d
            best_i = i
    return int(best_i)


def process_label_from_meeting(
    *,
    cur: Cell,
    task_goal: Cell,
    stage_goal: Cell,
    commit_cells: Sequence[Cell],
    cands: Sequence[Tuple[int, Cell]],
    force_stay: bool = False,
) -> Tuple[int, int]:
    """Meeting-effective process labels → (endpoint_id, wait_k_id).

    Uses resolved ``stage_goal`` + PathCommit wait prefix — not raw StageNet
    teacher argmax (which collapses to FINAL).
    """
    if not cands:
        return 0, 0
    wait_raw = 0
    for c in commit_cells:
        if c == cur:
            wait_raw += 1
        else:
            break
    if force_stay:
        wait_raw = max(wait_raw, 1)
    wait_k_id = _nearest_wait_k_id(wait_raw)

    # In-place yield / gated wait → WAIT candidate.
    if stage_goal == cur and wait_raw >= 1:
        for i, (k, _) in enumerate(cands):
            if k == KIND_WAIT:
                return int(i), wait_k_id

    # Exact cell match (prefer non-WAIT).
    for i, (k, c) in enumerate(cands):
        if k != KIND_WAIT and c == stage_goal:
            return int(i), wait_k_id
    for i, (k, c) in enumerate(cands):
        if c == stage_goal:
            return int(i), wait_k_id

    # Task FINAL vs CLEAR pocket vs nearest cand.
    if stage_goal == task_goal:
        for i, (k, _) in enumerate(cands):
            if k == KIND_FINAL:
                return int(i), wait_k_id
    # Off-task stage_goal → prefer CLEAR, else nearest by Manhattan.
    best_i = 0
    best_s = 10**9
    for i, (k, c) in enumerate(cands):
        if k == KIND_WAIT:
            continue
        s = _manh(c, stage_goal)
        # Soft preference for CLEAR when not going to task goal.
        if stage_goal != task_goal and k == KIND_CLEAR:
            s -= 0.5
        if s < best_s:
            best_s = s
            best_i = i
    return int(best_i), wait_k_id


def _kind_to_role(kind: int, *, loaded: bool, assigned: bool) -> StageRole:
    if loaded:
        return StageRole.TO_DROP
    if kind == KIND_CLEAR or kind == KIND_WAIT:
        return StageRole.CLEAR if not assigned else StageRole.TO_PICK
    if assigned:
        return StageRole.TO_PICK
    return StageRole.IDLE


def _bfs_cells(start: Cell, goal: Cell, blocked: Set[Cell], *, limit: int = 80) -> List[Cell]:
    if start == goal:
        return []
    field = bfs_field(goal, blocked)
    if start not in field:
        return []
    cells: List[Cell] = []
    x = start
    for _ in range(limit):
        if x == goal:
            break
        best = x
        bd = field.get(x, 10_000)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (x[0] + dx, x[1] + dy)
            if not in_arena(nxt) or nxt in blocked:
                continue
            d = field.get(nxt, 10_000)
            if d < bd:
                bd = d
                best = nxt
        if best == x:
            break
        cells.append(best)
        x = best
    return cells


def decode_horizon_commit(
    *,
    cur: Cell,
    endpoint: Cell,
    wait_k: int,
    blocked: Set[Cell],
    horizon: int,
    reserved: Optional[Dict[int, Set[Cell]]] = None,
) -> List[Cell]:
    """WAIT prefix + BFS to endpoint, length == horizon."""
    h = int(horizon)
    wk = int(max(0, min(h, wait_k)))
    cells: List[Cell] = [cur] * wk
    path = _bfs_cells(cur, endpoint, blocked)
    p = cur
    for c in path:
        if len(cells) >= h:
            break
        t = len(cells)
        if reserved is not None and c in reserved.get(t, set()) and c != p:
            # stay one tick if contested
            cells.append(p)
            continue
        cells.append(c)
        p = c
    while len(cells) < h:
        cells.append(p)
    return cells[:h]


class StageHorizonNet(nn.Module):
    """CNN(map) + agent/cand MLP → endpoint logits + wait_k + priority."""

    arch = MID_ARCH

    def __init__(
        self,
        *,
        grid_channels: int = GRID_CHANNELS,
        agent_dim: int = AGENT_FEAT_V4,
        cand_dim: int = CAND_FEAT,
        n_cand: int = N_JOINT_CAND,
        map_hidden: int = 128,
        hidden: int = 128,
    ):
        super().__init__()
        self.n_cand = int(n_cand)
        self.grid_channels = int(grid_channels)
        self.agent_dim = int(agent_dim)
        self.cnn = nn.Sequential(
            nn.Conv2d(self.grid_channels, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, map_hidden, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.agent_enc = nn.Sequential(
            nn.Linear(agent_dim + map_hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.cand_enc = nn.Sequential(
            nn.Linear(cand_dim + hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.wait_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, N_WAIT_K),
        )
        self.pri_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(
        self,
        grid: torch.Tensor,
        agent: torch.Tensor,
        cands: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """→ ep_logits (B,K), wait_logits (B,4), pri (B,)."""
        if grid.dim() == 3:
            grid = grid.unsqueeze(0)
        if agent.dim() == 1:
            agent = agent.unsqueeze(0)
        if cands.dim() == 2:
            cands = cands.unsqueeze(0)
        if mask.dim() == 1:
            mask = mask.unsqueeze(0)
        h_map = self.cnn(grid).flatten(1)
        h = self.agent_enc(torch.cat([agent, h_map], dim=-1))
        b, k, _ = cands.shape
        h_exp = h.unsqueeze(1).expand(-1, k, -1)
        logits = self.cand_enc(torch.cat([cands, h_exp], dim=-1)).squeeze(-1)
        logits = logits.masked_fill(mask < 0.5, -1e9)
        wait_logits = self.wait_head(h)
        pri = self.pri_head(h).squeeze(-1)
        return logits, wait_logits, pri


# Alias
MidgameNet = StageHorizonNet
MidHorizonNet = StageHorizonNet


@dataclass
class MidStageStep:
    grid: np.ndarray
    agent: np.ndarray
    cands: np.ndarray  # (K, C)
    mask: np.ndarray
    endpoint_id: int
    wait_k_id: int
    meet_endpoint_id: int
    meet_wait_k_id: int = 0
    done_frac: float = 0.0
    agent_name: str = ""
    meet_id: int = -1


def compute_stage_reward(
    snap0: dict,
    snap1: dict,
    *,
    terminal: bool = False,
    to_rel: float = 0.0,
    sim_rel: float = 0.0,
    full100: bool = True,
) -> float:
    """Dense Meeting-window reward from fleet snapshots."""
    d_done = float(snap1.get("done", 0) - snap0.get("done", 0))
    d_manh = float(snap0.get("sum_manh_busy", 0.0) - snap1.get("sum_manh_busy", 0.0))
    d_stall = float(snap0.get("stall", 0) - snap1.get("stall", 0))
    d_streak = float(snap0.get("sum_streak", 0.0) - snap1.get("sum_streak", 0.0))
    r = 2.0 * d_done + 0.02 * d_manh + 0.01 * d_stall + 0.005 * d_streak
    if d_done <= 0 and float(snap1.get("stall", 0) - snap0.get("stall", 0)) > 0:
        r -= 1.0
    if terminal:
        if not full100:
            r -= 5.0
        else:
            r += 3.0 * float(to_rel) + 1.0 * float(sim_rel)
    return float(max(-3.0, min(3.0, r)))


@dataclass
class MidRollout:
    steps: List[MidStageStep] = field(default_factory=list)

    def clear(self) -> None:
        self.steps.clear()


class MidgamePolicy:
    """Joint stage+endpoint policy used inside run_meeting."""

    def __init__(
        self,
        net: StageHorizonNet,
        *,
        device: str = "cpu",
        explore: bool = False,
        record: bool = False,
        temperature: float = 1.15,
        horizon: int = DEFAULT_H,
        mid_done_frac: float = 1.01,
    ):
        self.net = net.to(device)
        self.net.eval()
        self.device = device
        self.explore = bool(explore)
        self.record = bool(record)
        self.temperature = float(temperature)
        self.horizon = int(horizon)
        self.mid_done_frac = float(mid_done_frac)
        self.rollout = MidRollout()
        self.last_wait_k: Dict[str, int] = {}
        # Indices into rollout.steps awaiting Meeting process labels.
        self._pending_step_ids: List[int] = []
        self._meet_id = -1
        self._open_meet: Optional[dict] = None
        self.meeting_log: List[dict] = []

    def reset_rollout(self) -> None:
        self.rollout.clear()
        self.last_wait_k.clear()
        self._pending_step_ids.clear()
        self._meet_id = -1
        self._open_meet = None
        self.meeting_log = []

    def begin_meeting(self, t: int, snap: dict) -> None:
        """Close previous window (if any), then open a new Meeting stage."""
        if self._open_meet is not None:
            self.end_meeting(t, snap, terminal=False)
        self._meet_id += 1
        self._open_meet = {
            "meet_id": int(self._meet_id),
            "t0": int(t),
            "snap0": dict(snap),
        }

    def end_meeting(
        self,
        t: int,
        snap: dict,
        *,
        terminal: bool = False,
        to_rel: float = 0.0,
        sim_rel: float = 0.0,
        full100: bool = True,
    ) -> Optional[float]:
        """Score the open Meeting window against ``snap`` and append to meeting_log."""
        if self._open_meet is None:
            return None
        snap0 = self._open_meet["snap0"]
        reward = compute_stage_reward(
            snap0,
            snap,
            terminal=bool(terminal),
            to_rel=float(to_rel),
            sim_rel=float(sim_rel),
            full100=bool(full100),
        )
        self.meeting_log.append(
            {
                "meet_id": int(self._open_meet["meet_id"]),
                "t0": int(self._open_meet["t0"]),
                "t1": int(t),
                "snap0": dict(snap0),
                "snap1": dict(snap),
                "reward": float(reward),
                "terminal": bool(terminal),
            }
        )
        self._open_meet = None
        return float(reward)

    def finalize_episode(
        self,
        t: int,
        snap: dict,
        *,
        to_rel: float = 0.0,
        sim_rel: float = 0.0,
        full100: bool = True,
    ) -> None:
        """Close the last open window with terminal dual bonus."""
        if self._open_meet is not None:
            self.end_meeting(
                t,
                snap,
                terminal=True,
                to_rel=to_rel,
                sim_rel=sim_rel,
                full100=full100,
            )

    @torch.no_grad()
    def choose_stages(
        self,
        *,
        names: List[str],
        poses: Dict[str, Pose],
        goals: Dict[str, Cell],
        paths: Dict[str, List[Cell]],
        blocked: Set[Cell],
        loaded: Set[str],
        assigned: Set[str],
        blocked_streak: Dict[str, int],
        stay_penalty: Optional[np.ndarray],
        conflict_heat: Optional[np.ndarray],
        region_occ: Dict,
        pickups: Optional[Sequence[Cell]] = None,
        dropoffs: Optional[Sequence[Cell]] = None,
        urgent: Optional[Set[str]] = None,
        done: int = 0,
        total: int = 100,
        remaining: int = 0,
        stall: int = 0,
        t: int = 0,
        edge_cost_fn=None,
        remaining_time: Optional[Dict[str, int]] = None,
        now: int = 0,
        assign_policy=None,
        meet_ref: Optional[Dict[str, StageChoice]] = None,
        **_kwargs,
    ) -> Dict[str, StageChoice]:
        del remaining_time, now, assign_policy, meet_ref  # meet labels come later
        urg = urgent or set()
        positions = {n: poses[n][:2] for n in names}
        occupied = set(positions.values())
        done_frac = float(done) / float(max(1, total))
        shared = build_shared_grid(
            blocked=blocked,
            agent_cells=list(positions.values()),
            pickups=list(pickups or []),
            dropoffs=list(dropoffs or []),
        )
        choices: Dict[str, StageChoice] = {}
        self.last_wait_k = {}
        self._pending_step_ids = []

        for n in names:
            cur = positions[n]
            final = goals.get(n, cur)
            path = paths.get(n) or []
            cands = build_joint_candidates(
                cur=cur,
                final=final,
                path=path,
                blocked=blocked,
                stay_penalty=stay_penalty,
                occupied=occupied - {cur},
            )
            heat = 0.0
            if conflict_heat is not None and in_arena(cur):
                try:
                    heat = float(conflict_heat[cur[1], cur[0]])
                except Exception:  # noqa: BLE001
                    heat = 0.0
            rid = region_id(final)
            roc = float(region_occ.get(rid, 0.0)) if region_occ else 0.0
            agent = _agent_feat_v4(
                cur=cur,
                final=final,
                loaded=n in loaded,
                assigned=n in assigned,
                streak=int(blocked_streak.get(n, 0)),
                region_occ=roc,
                heat=heat,
                urgent=n in urg,
                done_frac=done_frac,
                remaining=int(remaining),
                stall=int(stall),
            )
            cand_feats = []
            mask = np.ones(N_JOINT_CAND, dtype=np.float32)
            for i, (kind, cell) in enumerate(cands):
                ec = 0.0
                if edge_cost_fn is not None and cell != cur:
                    try:
                        ec = float(edge_cost_fn(cur, cell))
                    except Exception:  # noqa: BLE001
                        ec = 0.0
                if cell in blocked and kind != KIND_WAIT:
                    mask[i] = 0.0
                cand_feats.append(
                    _cand_feat_v4(
                        cur=cur,
                        final=final,
                        kind=kind,
                        cell=cell,
                        stay_penalty=stay_penalty,
                        occupied=occupied - {cur},
                        edge_cost=ec,
                        region_occ=roc,
                    )
                )
            cmat = np.stack(cand_feats, axis=0)
            grid = build_agent_grid(shared, ego=cur, goal=final)

            g_t = torch.as_tensor(grid, dtype=torch.float32, device=self.device)
            a_t = torch.as_tensor(agent, dtype=torch.float32, device=self.device)
            c_t = torch.as_tensor(cmat, dtype=torch.float32, device=self.device)
            m_t = torch.as_tensor(mask, dtype=torch.float32, device=self.device)
            ep_logits, wait_logits, pri = self.net(g_t, a_t, c_t, m_t)
            ep_logits = ep_logits.squeeze(0)
            wait_logits = wait_logits.squeeze(0)
            pri_v = float(pri.squeeze().item())

            if self.explore:
                dist = torch.distributions.Categorical(
                    logits=ep_logits / max(1e-3, self.temperature)
                )
                ep_id = int(dist.sample().item())
                wdist = torch.distributions.Categorical(
                    logits=wait_logits / max(1e-3, self.temperature)
                )
                wk_id = int(wdist.sample().item())
            else:
                ep_id = int(torch.argmax(ep_logits).item())
                wk_id = int(torch.argmax(wait_logits).item())
            if mask[ep_id] < 0.5:
                ep_id = int(np.argmax(mask))

            kind, cell = cands[ep_id]
            wait_k = int(WAIT_K_OPTS[wk_id])
            # WAIT candidate ⇒ force some wait
            if kind == KIND_WAIT:
                wait_k = max(wait_k, 1)
                cell = cur
                kind = KIND_CLEAR
            self.last_wait_k[n] = wait_k

            role = _kind_to_role(kind, loaded=n in loaded, assigned=n in assigned)
            # Carriers always keep FINAL cell as unload goal geometry for contracts,
            # but CLEAR demotions use chosen cell.
            out_kind = kind if kind >= 0 else KIND_CLEAR
            choices[n] = StageChoice(
                agent=n,
                kind=int(out_kind),
                cell=cell,
                role=role,
                priority=pri_v,
                logits=ep_logits.detach().cpu().numpy(),
            )

            if self.record and done_frac < self.mid_done_frac:
                # meet_* filled by annotate_process_supervision after Meeting shadow.
                self._pending_step_ids.append(len(self.rollout.steps))
                self.rollout.steps.append(
                    MidStageStep(
                        grid=grid.astype(np.float16),
                        agent=agent.astype(np.float32),
                        cands=cmat.astype(np.float32),
                        mask=mask.astype(np.float32),
                        endpoint_id=int(ep_id),
                        wait_k_id=int(wk_id),
                        meet_endpoint_id=-1,
                        meet_wait_k_id=0,
                        done_frac=float(done_frac),
                        agent_name=str(n),
                        meet_id=int(self._meet_id),
                    )
                )
        return choices

    def annotate_process_supervision(
        self,
        *,
        names: List[str],
        poses: Dict[str, Pose],
        goals: Dict[str, Cell],
        paths: Dict[str, List[Cell]],
        blocked: Set[Cell],
        stage_goals: Dict[str, Cell],
        commits: Dict[str, PathCommit],
        force_stay: Set[str],
        stay_penalty: Optional[np.ndarray] = None,
    ) -> None:
        """Patch pending steps with Meeting-effective process labels (shadow path)."""
        if not self._pending_step_ids:
            return
        positions = {n: poses[n][:2] for n in names}
        occupied = set(positions.values())
        by_agent = {self.rollout.steps[i].agent_name: i for i in self._pending_step_ids}
        for n in names:
            sid = by_agent.get(n)
            if sid is None:
                continue
            cur = positions[n]
            task_g = goals.get(n, cur)
            path = paths.get(n) or []
            cands = build_joint_candidates(
                cur=cur,
                final=task_g,
                path=path,
                blocked=blocked,
                stay_penalty=stay_penalty,
                occupied=occupied - {cur},
            )
            pc = commits.get(n)
            cells = list(pc.cells) if pc is not None else []
            ep_id, wk_id = process_label_from_meeting(
                cur=cur,
                task_goal=task_g,
                stage_goal=stage_goals.get(n, task_g),
                commit_cells=cells,
                cands=cands,
                force_stay=n in force_stay,
            )
            step = self.rollout.steps[sid]
            step.meet_endpoint_id = int(ep_id)
            step.meet_wait_k_id = int(wk_id)
        self._pending_step_ids.clear()

    def apply_wait_prefixes(
        self,
        commits: Dict[str, PathCommit],
        positions: Dict[str, Cell],
        *,
        horizon: int,
    ) -> Dict[str, PathCommit]:
        """Prefix commits with wait_k stays (from last choose_stages)."""
        h = int(horizon)
        out = dict(commits)
        for n, wk in self.last_wait_k.items():
            if wk <= 0 or n not in out:
                continue
            cur = positions[n]
            pc = out[n]
            cells = [cur] * int(wk) + list(pc.cells)
            out[n] = PathCommit(
                agent=n,
                cells=cells[:h],
                goal=pc.goal,
                priority=pc.priority,
            )
        return out


def save_midgame_net(net: StageHorizonNet, path: Path | None = None, **meta) -> Path:
    path = Path(path or MIDGAME_CKPT)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": net.state_dict(),
            "meta": {"arch": MID_ARCH, **meta},
            "kind": "midgame",
            "arch": MID_ARCH,
            "n_cand": N_JOINT_CAND,
            "n_wait_k": N_WAIT_K,
            "map_size": MAP_SIZE,
        },
        path,
    )
    return path


def load_midgame_net(
    path: Path | None = None, *, device: str = "cpu"
) -> Optional[StageHorizonNet]:
    candidates = []
    if path is not None:
        candidates.append(Path(path))
    env = str(os.environ.get("GREED_MIDGAME_CKPT", "") or "").strip()
    if env:
        candidates.append(Path(env))
    candidates.append(MIDGAME_CKPT)
    for p in candidates:
        if p is None or not p.is_file():
            continue
        blob = torch.load(p, map_location=device, weights_only=False)
        sd = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
        arch = ""
        if isinstance(blob, dict):
            arch = str(blob.get("arch") or (blob.get("meta") or {}).get("arch") or "")
        if arch and "v4" not in arch and "stage" not in arch:
            # skip v1/v2/v3 trajectory heads
            if not any(k.startswith("cand_enc.") for k in sd) or any(
                k.startswith("gru.") for k in sd
            ):
                if any(k.startswith("gru.") for k in sd) or any(
                    k.startswith("head.") for k in sd
                ):
                    print(f"[midgame] skip non-v4 ckpt {p.name}", flush=True)
                    continue
        net = StageHorizonNet().to(device)
        net.load_state_dict(sd, strict=False)
        net.eval()
        return net
    return None


def make_midgame_policy(
    *,
    ckpt: Optional[str] = None,
    device: str = "cpu",
    explore: bool = False,
    record: bool = False,
    temperature: Optional[float] = None,
    mid_done_frac: Optional[float] = None,
    state_dict: Optional[dict] = None,
    net: Optional[StageHorizonNet] = None,
    **_kwargs,
) -> MidgamePolicy:
    if net is None:
        path = Path(ckpt) if ckpt else None
        net = load_midgame_net(path, device=device)
        if net is None:
            net = StageHorizonNet().to(device)
    if state_dict is not None:
        net.load_state_dict(state_dict, strict=False)
        net.to(device)
        net.eval()
    temp = (
        float(temperature)
        if temperature is not None
        else float(os.environ.get("GREED_MIDGAME_TEMP", "1.15") or 1.15)
    )
    mdf = (
        float(mid_done_frac)
        if mid_done_frac is not None
        else float(os.environ.get("GREED_MIDGAME_DONE_FRAC", "1.01") or 1.01)
    )
    return MidgamePolicy(
        net,
        device=device,
        explore=explore,
        record=record,
        temperature=temp,
        horizon=midgame_horizon(),
        mid_done_frac=mdf,
    )
