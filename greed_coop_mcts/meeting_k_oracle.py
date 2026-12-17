"""Meeting-level K search via short-window roll (not instantaneous heuristic).

At each Meeting, for each candidate K: follow PathCommits then greedy goal
steps for ``horizon`` ticks with claim budget = K; score Δdone / urgent /
progress / stall; pick argmax. Train FACN only after this teacher lifts dual.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from greed_coop_mcts.facn_net import (
    K_MAX_ABS,
    K_MIN,
    FacnController,
    build_dyn_feat,
)
from greed_coop_mcts.glocal_rh import PathCommit
from greed_coop_mcts.rule_obs import Pose
from greed_coop_mcts.urgent_tasks import is_urgent, parse_remaining_time

Cell = Tuple[int, int]
_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def meet_k_search_enabled() -> bool:
    return str(os.environ.get("GREED_FACN_MEET_K_SEARCH", "")).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def meet_k_lo() -> int:
    env = str(os.environ.get("GREED_FACN_MEET_K_LO", "") or "").strip()
    if env:
        try:
            return max(K_MIN, int(env))
        except ValueError:
            pass
    return int(K_MIN)


def meet_k_hi(n_agents: int) -> int:
    env = str(os.environ.get("GREED_FACN_MEET_K_HI", "") or "").strip()
    if env:
        try:
            return max(K_MIN, min(int(env), int(n_agents), K_MAX_ABS))
        except ValueError:
            pass
    return max(K_MIN, min(8, int(n_agents), K_MAX_ABS))


def meet_k_horizon(meet_w: int) -> int:
    env = str(os.environ.get("GREED_FACN_MEET_K_H", "") or "").strip()
    if env:
        try:
            return max(16, int(env))
        except ValueError:
            pass
    # Need long enough for claim→pickup→unload to show up in the roll.
    return max(64, int(meet_w) * 4)


def _manh(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _task_pickup(task: dict, st: Any) -> Optional[Cell]:
    sp = task.get("start_point") or task.get("start") or st
    if isinstance(sp, (list, tuple)) and len(sp) >= 2:
        return (int(sp[0]), int(sp[1]))
    return None


def _nearest_pad(pos: Cell, pads: Sequence[Cell]) -> Optional[Cell]:
    if not pads:
        return None
    return min(pads, key=lambda p: _manh(pos, p))


def score_window(
    *,
    d_done: int,
    d_urg_ok: int,
    d_urg_to: int,
    d_stall: int,
    prog: float,
    urg_claimed: int,
    n_busy_peak: int,
    k: int,
    busy0: int,
    idle_end: int,
    urg_left: int,
) -> float:
    """Higher better — dual-aligned (timeout first, then progress)."""
    h = (
        4.0 * float(d_done)
        + 6.0 * float(d_urg_ok)
        - 10.0 * float(d_urg_to)
        + 0.08 * float(prog)
        + 1.5 * float(urg_claimed)
        + 0.25 * float(n_busy_peak)  # reward utilizing the K budget
        - 0.35 * float(max(0, d_stall))
    )
    # Idle while urgent work remains: push K up.
    if urg_left > 0 and idle_end > 0:
        h -= 0.8 * float(min(idle_end, urg_left))
    # Congestion tax when K >> busy0 and stalls appear.
    over = max(0, int(k) - max(int(busy0) + 2, 4))
    h -= 0.12 * float(over) * (1.0 + 0.1 * float(max(0, d_stall)))
    return float(h)


def _roll_window_with_k(
    *,
    k: int,
    names: Sequence[str],
    poses: Dict[str, Pose],
    commits: Dict[str, PathCommit],
    goals: Dict[str, Cell],
    carrying: Dict[str, dict],
    assigned: Dict[str, dict],
    queues: Dict[Any, list],
    blocked_streak: Dict[str, int],
    force_stay: Set[str],
    unload_pad_fn,
    horizon: int,
    done: int,
    stall: int,
    now: int,
) -> Tuple[float, Dict[str, int]]:
    """Commit follow, then greedy goal steps; claim while busy < K."""
    pos: Dict[str, Cell] = {n: poses[n][:2] for n in names}
    cells = {
        n: list(commits[n].cells) if n in commits and commits[n].cells else []
        for n in names
    }
    carry = {n: dict(carrying[n]) for n in carrying}
    assign = {n: dict(assigned[n]) for n in assigned}
    goal = dict(goals)
    qcopy: Dict[Any, list] = {
        st: [dict(t) for t in (queues.get(st) or [])] for st in queues
    }
    done_i = int(done)
    urg_ok = 0
    urg_to = 0
    urg_claimed = 0
    stall_ticks = 0
    busy0 = len(carry) + len(assign)
    prog0 = 0.0
    for n in names:
        g = goal.get(n)
        if g is not None:
            prog0 += float(_manh(pos[n], g))

    def _busy() -> int:
        return len(carry) + len(assign)

    def _retarget_unload(n: str) -> None:
        pads: List[Cell] = []
        try:
            pads = list(unload_pad_fn(str(carry[n].get("destination") or "")))
        except Exception:  # noqa: BLE001
            pads = []
        npad = _nearest_pad(pos[n], pads)
        if npad is not None:
            goal[n] = npad

    def _shed_to_k() -> None:
        """If over budget, release non-carrying assigns (lowest urgency first)."""
        while _busy() > int(k):
            # Never shed carriers — only drop approach/assign.
            cands = [n for n in list(assign.keys()) if n not in carry]
            if not cands:
                break
            def _shed_key(n: str) -> Tuple[int, int]:
                task = assign[n]
                urg = 0 if is_urgent(task) else 1
                g = goal.get(n, pos[n])
                return (0 if urg == 0 else 1, -_manh(pos[n], g))
            # Drop non-urgent farthest first.
            cands.sort(key=_shed_key, reverse=True)
            n = cands[0]
            task = assign.pop(n)
            # Return task to a queue bucket.
            st = task.get("start_point") or task.get("start") or task.get("station")
            key = st if st in qcopy else next(iter(qcopy), None)
            if key is not None:
                qcopy.setdefault(key, []).append(task)
            goal.pop(n, None)

    def _try_claim() -> None:
        nonlocal urg_claimed
        _shed_to_k()
        while _busy() < int(k):
            idle = [
                n
                for n in names
                if n not in carry and n not in assign and n not in force_stay
            ]
            if not idle:
                break
            best = None
            for st, qq in qcopy.items():
                if not qq:
                    continue
                for ti, task in enumerate(qq):
                    pickup = _task_pickup(task, st)
                    if pickup is None:
                        continue
                    urg = 0 if is_urgent(task) else 1
                    for agv in idle:
                        d = _manh(pos[agv], pickup)
                        cand = (urg, d, st, ti, agv, task, pickup)
                        if best is None or cand[:2] < best[:2]:
                            best = cand
            if best is None:
                break
            urg_r, _d, st, ti, agv, task, pickup = best
            assign[agv] = dict(task)
            qcopy[st].pop(ti)
            goal[agv] = pickup
            if urg_r == 0:
                urg_claimed += 1

    # Seed unload goals for carriers already holding.
    for n in list(carry.keys()):
        _retarget_unload(n)
    _shed_to_k()
    n_claimed0 = _busy()

    busy_peak = _busy()
    for t in range(int(horizon)):
        _try_claim()
        busy_peak = max(busy_peak, _busy())
        order = sorted(names, key=lambda n: (-int(blocked_streak.get(n, 0)), n))
        occ: Set[Cell] = set()
        moved_any = False
        for n in order:
            cur = pos[n]
            nxt = cur
            if n not in force_stay:
                if cells.get(n):
                    cand = cells[n].pop(0)
                    if cand not in occ:
                        nxt = cand
                else:
                    g = goal.get(n)
                    if g is not None and cur != g:
                        best_d = _manh(cur, g)
                        for dx, dy in _DIRS:
                            p2 = (cur[0] + dx, cur[1] + dy)
                            if p2 in occ:
                                continue
                            d2 = _manh(p2, g)
                            if d2 < best_d:
                                best_d = d2
                                nxt = p2
            if nxt != cur:
                moved_any = True
            occ.add(nxt)
            pos[n] = nxt

            if n in assign and n not in carry:
                g = goal.get(n, cur)
                if _manh(nxt, g) <= 1:
                    carry[n] = dict(assign.pop(n))
                    _retarget_unload(n)
            if n in carry:
                pads: List[Cell] = []
                try:
                    pads = list(
                        unload_pad_fn(str(carry[n].get("destination") or ""))
                    )
                except Exception:  # noqa: BLE001
                    pads = []
                if any(_manh(nxt, p) <= 1 for p in pads):
                    task = carry.pop(n)
                    done_i += 1
                    goal.pop(n, None)
                    if is_urgent(task):
                        rt = parse_remaining_time(task.get("remaining_time"))
                        if rt is None or int(rt) >= int(now) + t:
                            urg_ok += 1
                        else:
                            urg_to += 1

        if done_i <= done and not moved_any and t > 4:
            stall_ticks += 1
        elif done_i <= done and t > horizon // 3 and not moved_any:
            stall_ticks += 1

    # Urgent still held past deadline inside window → timeout risk.
    for n, task in carry.items():
        if not is_urgent(task):
            continue
        rt = parse_remaining_time(task.get("remaining_time"))
        if rt is not None and int(rt) < int(now) + int(horizon):
            pads = []
            try:
                pads = list(unload_pad_fn(str(task.get("destination") or "")))
            except Exception:  # noqa: BLE001
                pads = []
            if not any(_manh(pos[n], p) <= 1 for p in pads):
                urg_to += 1

    prog1 = 0.0
    for n in names:
        g = goal.get(n)
        if g is not None:
            prog1 += float(_manh(pos[n], g))
    prog = float(prog0 - prog1)  # positive = closer

    urg_left = 0
    for qq in qcopy.values():
        for task in qq:
            if is_urgent(task):
                urg_left += 1
    idle_end = sum(
        1
        for n in names
        if n not in carry and n not in assign and n not in force_stay
    )

    h = score_window(
        d_done=done_i - int(done),
        d_urg_ok=urg_ok,
        d_urg_to=urg_to,
        d_stall=stall_ticks,
        prog=prog,
        urg_claimed=urg_claimed,
        n_busy_peak=int(busy_peak),
        k=int(k),
        busy0=busy0,
        idle_end=idle_end,
        urg_left=urg_left,
    )
    stats = {
        "d_done": done_i - int(done),
        "d_urg_ok": urg_ok,
        "d_urg_to": urg_to,
        "d_stall": stall_ticks,
        "prog": int(prog),
        "urg_claimed": urg_claimed,
        "busy_peak": int(busy_peak),
        "n0": int(n_claimed0),
    }
    return float(h), stats


def build_meeting_feat(
    facn: FacnController,
    *,
    busy: int,
    idle: int,
    remaining: int,
    total: int,
    done_rate: float,
    stall: int,
    avg_h: float,
    serial_on: bool,
    urgent_pending: int,
    urgent_inflight: int,
    throat_occ: int = 0,
    same_dest_cluster: int = 0,
    region_occ: float = 0.0,
    n_dest_gates: int = 0,
    n_repair_win: int = 0,
    conflict_heat: float = 0.0,
) -> np.ndarray:
    tot = max(int(total), int(remaining), 1)
    done_frac = 1.0 - float(remaining) / float(tot)
    k_now = int(facn.current_k(remaining=remaining))
    dyn = build_dyn_feat(
        busy=int(busy),
        idle=int(idle),
        remaining=int(remaining),
        done_rate=float(done_rate),
        stall=int(stall),
        avg_h=float(avg_h),
        n_repair_win=int(n_repair_win),
        conflict_heat=float(conflict_heat),
        region_occ=float(region_occ),
        n_dest_gates=int(n_dest_gates),
        same_dest_cluster=int(same_dest_cluster),
        throat_occ=int(throat_occ),
        n_agents=int(facn.n_agents),
        k_cur=k_now,
        k_tbc=int(facn.k_tbc),
        done_frac=float(done_frac),
        phase=int(facn.phase),
        claim_hunger=int(facn.claim_hunger),
        serial_on=bool(serial_on),
        sticky_delta=int(facn.delta),
        urgent_pending=int(urgent_pending),
        urgent_inflight=int(urgent_inflight),
    )
    return facn._align_feat(dyn).astype(np.float32)


def search_best_meeting_k(
    *,
    facn: FacnController,
    names: Sequence[str],
    poses: Dict[str, Pose],
    commits: Dict[str, PathCommit],
    goals: Dict[str, Cell],
    carrying: Dict[str, dict],
    assigned: Dict[str, dict],
    queues: Dict[Any, list],
    blocked_streak: Dict[str, int],
    force_stay: Set[str],
    unload_pad_fn,
    horizon: int,
    done: int,
    stall: int,
    now: int,
    busy: int,
    idle: int,
    remaining: int,
    total: int,
    done_rate: float,
    serial_on: bool,
    urgent_pending: int = 0,
    urgent_inflight: int = 0,
    throat_occ: int = 0,
    same_dest_cluster: int = 0,
    region_occ: float = 0.0,
    n_dest_gates: int = 0,
    n_repair_win: int = 0,
    avg_h: float = 12.0,
    lo: Optional[int] = None,
    hi: Optional[int] = None,
) -> Tuple[int, np.ndarray, float, List[Tuple[int, float]]]:
    """Short-window sim per K; return (best_k, feat, best_H, scores)."""
    n_agents = int(facn.n_agents)
    lo_i = max(K_MIN, int(lo if lo is not None else meet_k_lo()))
    hi_i = int(hi if hi is not None else meet_k_hi(n_agents))
    hi_i = max(lo_i, min(hi_i, n_agents, K_MAX_ABS))
    feat = build_meeting_feat(
        facn,
        busy=busy,
        idle=idle,
        remaining=remaining,
        total=total,
        done_rate=done_rate,
        stall=stall,
        avg_h=avg_h,
        serial_on=serial_on,
        urgent_pending=urgent_pending,
        urgent_inflight=urgent_inflight,
        throat_occ=throat_occ,
        same_dest_cluster=same_dest_cluster,
        region_occ=region_occ,
        n_dest_gates=n_dest_gates,
        n_repair_win=n_repair_win,
    )
    scored: List[Tuple[int, float]] = []
    best_k = lo_i
    best_s = -1e18
    goals_base = dict(goals)
    h_roll = meet_k_horizon(int(horizon))
    for k in range(lo_i, hi_i + 1):
        h, _st = _roll_window_with_k(
            k=k,
            names=list(names),
            poses=poses,
            commits=commits,
            goals=dict(goals_base),
            carrying=carrying,
            assigned=assigned,
            queues=queues,
            blocked_streak=blocked_streak,
            force_stay=force_stay,
            unload_pad_fn=unload_pad_fn,
            horizon=h_roll,
            done=done,
            stall=stall,
            now=now,
        )
        scored.append((k, h))
        if h > best_s + 1e-9:
            best_s = h
            best_k = k
        elif abs(h - best_s) <= 1e-9:
            # Tie: prefer K closer to busy+urgent pressure, else mid.
            target = max(lo_i, min(hi_i, int(busy) + max(1, int(urgent_pending))))
            if abs(int(k) - target) < abs(int(best_k) - target):
                best_k = k
                best_s = h
    return int(best_k), feat, float(best_s), scored


def apply_meeting_k(facn: FacnController, k: int, *, remaining: int) -> int:
    """Force absolute Meeting K (bypass anti-starve floor in current_k)."""
    del remaining  # Meeting override is absolute until next Meeting.
    k = int(np.clip(k, K_MIN, min(int(facn.n_agents), K_MAX_ABS)))
    facn.delta = int(k) - int(facn.k_tbc)
    facn.ttl = int(facn.ttl_reset)
    facn.meet_override_k = int(k)
    return int(k)
