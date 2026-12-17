"""PGTM-lite + SLA-aware claim matching for Urgent tasks.

Assignment cost pillars (user-specified):
  1) empty-AGV → pickup distance
  2) path congestion / narrow corridors along approach (+ trip for Urgent)
  3) unload-destination pileup (in-flight load + agents near pads)

D-TP (deadline-aware): Urgent cost blends path features with SLA slack/miss.
DAD-θ: defer Normal claims when best slack is large and throat is busy;
        zero-slack / ETA>slack Urgent always forced.

Also: Urgent-before-Normal, optional steal, ranking residual / PACE hooks.
"""
from __future__ import annotations

import os
from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from greed_coop_mcts.grid_util import bfs_path_cells, manh
from greed_coop_mcts.pgcp import cell_degree
from greed_coop_mcts.urgent_tasks import (
    is_urgent,
    parse_remaining_time,
)

Cell = Tuple[int, int]
SPath = Callable[..., int]

# Path-length units. Dest load spreads AGVs across unload destinations.
W_DEST = 16.0
# Production repair: never rank Normal jobs by delivery length alone.
W_TRIP_DEST = 0.0
# Urgent: mild trip term so nearer pickup+drop pairs win under SLA.
W_TRIP_URGENT = 0.35
W_DEST_URGENT = 7.0
# Soft penalty per tick ETA exceeds remaining slack.
W_SLA_MISS = 40.0
# Path congestion: narrow (deg≤2), occupied cells, conflict heat.
W_NARROW = 3.0
W_OCC = 4.5
W_HEAT = 2.5
# Agents camping / approaching unload pads (Manhattan ≤2).
W_UNLOAD_NEAR = 6.0
W_UNLOAD_NEAR_URGENT = 3.5
# D-TP: α·SLA_term + (1-α)·path_features  (lower cost better).
# Env GREED_DTP_ALPHA overrides (suggest 0.4–0.6). Mild default — hard5
# showed α=0.5 + strong leftover term can regress timeout.
ALPHA_DTP = 0.4
# DAD-θ: defer Normal when slack ≥ this AND congestion above threshold.
DAD_SLACK_DEFER = 220.0
DAD_CONG_DEFER = 28.0
# PACE / ranking residual weights (env-tunable).
W_PACE = 1.0
W_RANK_RESIDUAL = 1.0


def dtp_alpha() -> float:
    raw = str(os.environ.get("GREED_DTP_ALPHA", "") or "").strip()
    if raw:
        try:
            return float(np.clip(float(raw), 0.0, 1.0))
        except ValueError:
            pass
    return float(ALPHA_DTP)


def dest_load_counts(
    *,
    carrying: Dict[str, dict],
    assigned: Dict[str, dict],
) -> Counter:
    c: Counter = Counter()
    for bag in (carrying, assigned):
        for task in bag.values():
            d = str(task.get("destination") or task.get("end_point") or "")
            if d:
                c[d] += 1
    return c


def should_fallback_greedy(
    *,
    stall: int,
    done: int,
    total: int,
    serial_mode: bool,
    stall_on: int = 80,
    rem_on: int = 5,
    done_frac_on: float = 0.95,
    urgent_pending: int = 0,
) -> bool:
    """P1: fall back to classic claim under stress / endgame.

    Keep AI assign when Urgent work is pending (SLA needs nearest matching).
    """
    if int(urgent_pending) > 0 and not bool(serial_mode):
        # Only fall back on deep stall / true endgame.
        if int(stall) < 160:
            tot = max(1, int(total))
            rem = max(0, tot - int(done))
            if rem > int(rem_on) and float(done) / float(tot) < float(done_frac_on):
                return False
    if bool(serial_mode):
        return True
    if int(stall) >= int(stall_on):
        return True
    tot = max(1, int(total))
    rem = max(0, tot - int(done))
    if rem <= int(rem_on):
        return True
    if float(done) / float(tot) >= float(done_frac_on):
        return True
    return False


def _eta_ticks(d_pick: float, d_trip: float) -> float:
    # Rough move+turn budget (~1.35× path length).
    return 1.35 * (float(d_pick) + float(d_trip)) + 8.0


def path_congestion(
    src: Cell,
    dst: Cell,
    *,
    blocked: Set[Cell],
    occupied: Set[Cell],
    conflict_heat: Optional[np.ndarray] = None,
    max_cells: int = 48,
) -> float:
    """Penalty for narrow corridors + occupancy + heat along a shortest path."""
    if src == dst:
        return 0.0
    path = bfs_path_cells(src, dst, blocked)
    if not path:
        # Unreachable / blocked — strong penalty so another AGV is preferred.
        return 80.0
    path = path[: int(max_cells)]
    narrow = 0
    occ = 0
    heat_s = 0.0
    h = conflict_heat
    for c in path:
        if cell_degree(c, blocked) <= 2:
            narrow += 1
        if c in occupied:
            occ += 1
        if h is not None:
            x, y = int(c[0]), int(c[1])
            if 0 <= y < h.shape[0] and 0 <= x < h.shape[1]:
                heat_s += float(h[y, x])
    return (
        float(W_NARROW) * float(narrow)
        + float(W_OCC) * float(occ)
        + float(W_HEAT) * float(heat_s)
    )


def unload_near_count(
    dest: str,
    *,
    pose: Dict[str, Sequence],
    unload_pads: Dict[str, Sequence[Cell]],
    radius: int = 2,
) -> int:
    """How many AGVs sit near this destination's unload pads."""
    pads = list(unload_pads.get(dest) or ())
    if not pads:
        return 0
    n = 0
    r = int(radius)
    for p in pose.values():
        cell = (int(p[0]), int(p[1]))
        if any(manh(cell, pad) <= r for pad in pads):
            n += 1
    return int(n)


def _pair_cost(
    *,
    task: dict,
    d_pick: float,
    d_trip: float,
    dest_load: float,
    now: int,
    release_t: int = 0,
    path_cong_pick: float = 0.0,
    path_cong_trip: float = 0.0,
    unload_near: float = 0.0,
    pace_ext: float = 0.0,
    rank_delta: float = 0.0,
) -> float:
    """Pair cost (lower better). Urgent uses D-TP blend of path + SLA."""
    urgent = is_urgent(task)
    if urgent:
        path_part = (
            float(d_pick)
            + float(W_TRIP_URGENT) * float(d_trip)
            + float(W_DEST_URGENT) * float(dest_load)
            + float(path_cong_pick)
            + 0.5 * float(path_cong_trip)
            + float(W_UNLOAD_NEAR_URGENT) * float(unload_near)
        )
        rt = parse_remaining_time(task.get("remaining_time"))
        if rt is not None:
            deadline = int(release_t) + int(rt)
            slack = float(deadline - int(now))
            eta = _eta_ticks(d_pick, d_trip)
            miss = max(0.0, eta - max(0.0, slack))
            leftover = slack - eta
            # Full miss penalty always (never α-diluted — hard5 regression fix).
            cval = path_part + float(W_SLA_MISS) * miss
            if miss <= 0.0:
                pressure = max(0.0, 1.0 - slack / max(1.0, float(rt)))
                cval *= 1.0 - 0.25 * pressure
            # D-TP soft term: prefer leftover slack among feasible AGVs.
            alpha = dtp_alpha()
            cval -= alpha * 0.25 * min(max(leftover, 0.0), 100.0)
        else:
            cval = path_part
        # Always keep urgent cheaper than comparable Normal.
        cval *= 0.55
        cval += float(W_PACE) * float(pace_ext)
        cval += float(W_RANK_RESIDUAL) * float(rank_delta)
        return float(cval)
    cval = (
        float(d_pick)
        + float(W_TRIP_DEST) * float(d_trip)
        + float(W_DEST) * float(dest_load)
        + float(path_cong_pick)
        + float(W_UNLOAD_NEAR) * float(unload_near)
        + float(W_PACE) * float(pace_ext)
        + float(W_RANK_RESIDUAL) * float(rank_delta)
    )
    return float(cval)


def should_force_urgent(
    task: dict,
    *,
    d_pick: float,
    d_trip: float,
    now: int,
    release_t: int = 0,
) -> bool:
    """Zero slack / ETA>slack → never defer Urgent (DAD safety cover)."""
    if not is_urgent(task):
        return False
    rt = parse_remaining_time(task.get("remaining_time"))
    if rt is None:
        return False
    slack = float(int(release_t) + int(rt) - int(now))
    if slack <= 0:
        return True
    return float(_eta_ticks(d_pick, d_trip)) > slack


def dad_enabled() -> bool:
    v = str(os.environ.get("GREED_DAD", "1")).strip().lower()
    return v not in ("0", "false", "off", "no")


def dad_should_defer_normal(
    *,
    urgent_cands: Sequence[Tuple[str, dict, Cell, str]],
    free_agvs: Sequence[str],
    pose: Dict[str, Sequence],
    spath: SPath,
    now: int,
    release_t: int = 0,
    conflict_heat: Optional[np.ndarray] = None,
    blocked: Optional[Set[Cell]] = None,
    occupied: Optional[Set[Cell]] = None,
    serial_mode: bool = False,
) -> bool:
    """DAD-θ: skip Normal claim slots this tick when slack is large + throat busy.

    Urgent with zero slack / ETA>slack is never deferred (caller still claims).
    Serial mode never defers. Disable with GREED_DAD=0.
    """
    if not dad_enabled():
        return False
    if bool(serial_mode) or not urgent_cands or not free_agvs:
        return False
    blk = set(blocked or ())
    occ = set(occupied or ())
    # Best (largest) slack among Urgent heads; also measure path cong of nearest AGV.
    best_slack = -1e18
    best_cong = 0.0
    any_force = False
    for _st, task, door, _dest in urgent_cands:
        rt = parse_remaining_time(task.get("remaining_time"))
        if rt is None:
            continue
        slack = float(int(release_t) + int(rt) - int(now))
        # Nearest free AGV for ETA / cong probe
        d_pick = 1e9
        best_agv_cell: Optional[Cell] = None
        for agv in free_agvs:
            a = pose[agv][:2]
            d = float(spath(a, door))
            if d < d_pick:
                d_pick = d
                best_agv_cell = (int(a[0]), int(a[1]))
        d_trip = 20.0  # mild proxy when drop unknown at defer gate
        if should_force_urgent(
            task, d_pick=d_pick, d_trip=d_trip, now=now, release_t=release_t
        ):
            any_force = True
        if slack > best_slack:
            best_slack = slack
            if best_agv_cell is not None and blk:
                door_c = (int(door[0]), int(door[1]))
                best_cong = path_congestion(
                    best_agv_cell,
                    door_c,
                    blocked=blk,
                    occupied=occ - {best_agv_cell},
                    conflict_heat=conflict_heat,
                )
            else:
                best_cong = 0.0
    # Force-Urgent never blocks Normal defer logic by itself — only defer when
    # slack is still large AND approach is congested (DAD-θ).
    if any_force and float(best_slack) < float(DAD_SLACK_DEFER) * 0.5:
        return False
    # Large slack + congested approach → don't burn Normal slots this tick.
    return (
        float(best_slack) >= float(DAD_SLACK_DEFER)
        and float(best_cong) >= float(DAD_CONG_DEFER)
    )


def match_claims(
    *,
    free_agvs: Sequence[str],
    candidates: Sequence[Tuple[str, dict, Cell, str]],
    pose: Dict[str, Sequence],
    spath: SPath,
    dest_load: Counter,
    slots: int,
    dropoffs: Optional[Dict[str, Cell]] = None,
    w_trip_dest: float = W_TRIP_DEST,
    w_dest: float = W_DEST,
    now: int = 0,
    release_t: int = 0,
    blocked: Optional[Set[Cell]] = None,
    occupied: Optional[Set[Cell]] = None,
    conflict_heat: Optional[np.ndarray] = None,
    unload_pads: Optional[Dict[str, Sequence[Cell]]] = None,
    defer_normal: bool = False,
    residual_fn: Optional[Callable[..., float]] = None,
    pace_fn: Optional[Callable[..., float]] = None,
) -> List[Tuple[str, str, dict]]:
    """Return up to ``slots`` (agv, station, task) pairs.

    Urgent candidates are exhausted before any Normal. Within each group,
    order is caller-provided (usually deadline-sorted). Each job picks the
    free AGV minimizing D-TP cost (+ optional ranking residual / PACE).
    When ``defer_normal`` (DAD), only Urgent pairs are claimed this tick.
    """
    del w_trip_dest, w_dest  # use module constants / per-task weights
    if slots <= 0 or not free_agvs or not candidates:
        return []

    urg = [c for c in candidates if is_urgent(c[1])]
    norm = [] if bool(defer_normal) else [c for c in candidates if not is_urgent(c[1])]
    # All urgents first (not truncated), then Normal up to remaining slots.
    ordered = list(urg) + list(norm)

    remaining = list(free_agvs)
    drops = dropoffs or {}
    load = Counter(dest_load)
    blk: Set[Cell] = set(blocked or ())
    occ: Set[Cell] = set(occupied or ())
    pads_map: Dict[str, Sequence[Cell]] = dict(unload_pads or {})
    # Cache path-congestion per (src,dst) within this claim tick.
    cong_cache: Dict[Tuple[Cell, Cell], float] = {}

    def _cong(a: Cell, b: Cell) -> float:
        key = (a, b)
        if key not in cong_cache:
            if not blk:
                cong_cache[key] = 0.0
            else:
                # Exclude the moving AGV's own cell from occupancy penalty.
                cong_cache[key] = path_congestion(
                    a,
                    b,
                    blocked=blk,
                    occupied=occ - {a},
                    conflict_heat=conflict_heat,
                )
        return float(cong_cache[key])

    near_cache: Dict[str, int] = {}

    def _near(dest: str) -> float:
        if not dest:
            return 0.0
        if dest not in near_cache:
            near_cache[dest] = unload_near_count(
                dest, pose=pose, unload_pads=pads_map
            )
        return float(near_cache[dest])

    out: List[Tuple[str, str, dict]] = []

    for st, task, door, dest in ordered:
        if len(out) >= int(slots) or not remaining:
            break
        dproxy = drops[dest] if dest in drops else door
        best_i = 0
        best_key: Tuple[float, str] = (1.0e18, "")
        for i, agv in enumerate(remaining):
            a = pose[agv][:2]
            a_cell = (int(a[0]), int(a[1]))
            door_c = (int(door[0]), int(door[1]))
            dproxy_c = (int(dproxy[0]), int(dproxy[1]))
            d_pick = float(spath(a, door))
            d_trip = float(spath(door, dproxy))
            cong_pick = _cong(a_cell, door_c)
            cong_trip = (
                _cong(door_c, dproxy_c) if is_urgent(task) else 0.0
            )
            near = _near(dest)
            dl = float(load.get(dest, 0))
            pace_ext = 0.0
            rank_delta = 0.0
            if pace_fn is not None:
                try:
                    pace_ext = float(
                        pace_fn(
                            d_pick=d_pick,
                            d_trip=d_trip,
                            path_cong=cong_pick + 0.5 * cong_trip,
                            dest_load=dl,
                            unload_near=near,
                            urgent=is_urgent(task),
                        )
                    )
                except Exception:  # noqa: BLE001
                    pace_ext = 0.0
            if residual_fn is not None:
                try:
                    rank_delta = float(
                        residual_fn(
                            task=task,
                            d_pick=d_pick,
                            d_trip=d_trip,
                            dest_load=dl,
                            path_cong_pick=cong_pick,
                            path_cong_trip=cong_trip,
                            unload_near=near,
                            now=int(now),
                            release_t=int(release_t),
                        )
                    )
                except Exception:  # noqa: BLE001
                    rank_delta = 0.0
            cval = _pair_cost(
                task=task,
                d_pick=d_pick,
                d_trip=d_trip,
                dest_load=dl,
                now=int(now),
                release_t=int(release_t),
                path_cong_pick=cong_pick,
                path_cong_trip=cong_trip,
                unload_near=near,
                pace_ext=pace_ext,
                rank_delta=rank_delta,
            )
            key = (cval, str(agv))
            if key < best_key:
                best_key = key
                best_i = i
        agv = remaining.pop(best_i)
        out.append((agv, st, dict(task)))
        if dest:
            load[dest] += 1
            # Optimistic: assigned AGV will head to dest pads → bump pileup.
            near_cache[dest] = int(near_cache.get(dest, 0)) + 1
    return out


def steal_assignee_for_urgent(
    *,
    free_agvs: Sequence[str],
    assigned: Dict[str, dict],
    pose: Dict[str, Sequence],
    urgent_cands: Sequence[Tuple[str, dict, Cell, str]],
    spath: SPath,
    approach_station: Dict[str, str],
    now: int = 0,
    release_t: int = 0,
    min_gain: int = 5,
    blocked: Optional[Set[Cell]] = None,
    occupied: Optional[Set[Cell]] = None,
    conflict_heat: Optional[np.ndarray] = None,
    dropoffs: Optional[Dict[str, Cell]] = None,
    dest_load: Optional[Counter] = None,
    unload_pads: Optional[Dict[str, Sequence[Cell]]] = None,
    early_steal: bool = False,
) -> List[Tuple[str, str, dict, str, dict]]:
    """Optionally steal a Normal approacher for a nearer/clearer Urgent pickup.

    Steal score uses the same D-TP cong+SLA cost as ``match_claims``.
    Returns list of (agv, urg_station, urg_task, stolen_station, stolen_task).
    """
    if not urgent_cands:
        return []
    # Only steal Normal assignees (never Urgent / carriers — carriers not in assigned).
    normal_asg = [
        (n, t)
        for n, t in assigned.items()
        if not is_urgent(t)
    ]
    if not normal_asg and not free_agvs:
        return []

    used_agv: set = set()
    used_st: set = set()
    steals: List[Tuple[str, str, dict, str, dict]] = []
    blk = set(blocked or ())
    occ = set(occupied or ())
    drops = dropoffs or {}
    load = Counter(dest_load or {})
    pads_map: Dict[str, Sequence[Cell]] = dict(unload_pads or {})

    def _score(agv: str, task: dict, door: Cell, dest: str) -> float:
        a = pose[agv][:2]
        a_c = (int(a[0]), int(a[1]))
        door_c = (int(door[0]), int(door[1]))
        dproxy = drops[dest] if dest in drops else door
        dproxy_c = (int(dproxy[0]), int(dproxy[1]))
        d_pick = float(spath(a, door))
        d_trip = float(spath(door, dproxy))
        cong_pick = (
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
            if blk
            else 0.0
        )
        near = float(
            unload_near_count(dest, pose=pose, unload_pads=pads_map)
            if dest and pads_map
            else 0
        )
        return _pair_cost(
            task=task,
            d_pick=d_pick,
            d_trip=d_trip,
            dest_load=float(load.get(dest, 0)),
            now=int(now),
            release_t=int(release_t),
            path_cong_pick=cong_pick,
            path_cong_trip=cong_trip,
            unload_near=near,
        )

    for st, task, door, dest in urgent_cands:
        if st in used_st:
            continue
        # Same-pad: Normal approacher at this station yields to Urgent head.
        if st in approach_station:
            agv = approach_station.get(st)
            stolen = assigned.get(agv) if agv else None
            if (
                agv
                and agv not in used_agv
                and stolen is not None
                and not is_urgent(stolen)
            ):
                steals.append((agv, st, dict(task), st, dict(stolen)))
                used_agv.add(agv)
                used_st.add(st)
            continue
        # Best among free + Normal assignees
        pool: List[Tuple[str, Optional[dict]]] = [
            (a, None) for a in free_agvs if a not in used_agv
        ]
        pool.extend((n, t) for n, t in normal_asg if n not in used_agv)
        if not pool:
            break
        best = None  # (score, agv, stolen_task_or_None)
        for agv, stolen in pool:
            sc = _score(agv, task, door, dest)
            key = (sc, agv)
            if best is None or key < (best[0], best[1]):
                best = (sc, agv, stolen)
        if best is None:
            continue
        sc_best, agv, stolen = best
        # Only steal if better than best free by min_gain
        free_scores = [
            _score(a, task, door, dest)
            for a in free_agvs
            if a not in used_agv
        ]
        sc_free = min(free_scores) if free_scores else 1e18
        if stolen is None:
            # Pure free claim — leave to match_claims
            continue
        rt = parse_remaining_time(task.get("remaining_time"))
        slack = (
            int(release_t) + int(rt) - int(now) if rt is not None else 10**9
        )
        tight = rt is not None and slack <= max(60, int(0.35 * int(rt)))
        a = pose[agv][:2]
        dproxy = drops[dest] if dest in drops else door
        force = should_force_urgent(
            task,
            d_pick=float(spath(a, door)),
            d_trip=float(spath(door, dproxy)),
            now=int(now),
            release_t=int(release_t),
        )
        # Need meaningful gain vs best free, unless SLA is already tight
        # and no free AGV exists / free is clearly worse.
        gain = float(sc_free) - float(sc_best)
        need = 1.5 if (tight or force) else float(min_gain)
        if bool(early_steal):
            # AI teacher: reallocate before slack is already gone.
            if free_scores and gain < float(min_gain):
                continue
        else:
            if gain < need and not ((tight or force) and not free_scores):
                continue
            if free_scores and sc_free <= max(0, slack) // 2 and not (
                tight or force
            ):
                continue
        stolen_st = str(stolen.get("start_point") or "")
        steals.append((agv, st, dict(task), stolen_st, dict(stolen)))
        used_agv.add(agv)
        used_st.add(st)
    return steals


def resolve_ai_assign(flag: bool) -> bool:
    """Kwarg default with optional ``GREED_AI_ASSIGN`` override (0/1)."""
    import os

    v = str(os.environ.get("GREED_AI_ASSIGN", "")).strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    return bool(flag)
