"""Sequential Meeting stage search: maximize heuristic H per window, then lock.

At each meeting, evaluate K candidate StageHorizon / StageNet plans on a short
commit roll-forward (no full solve fork), pick argmax H, commit that plan.
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from greed_coop_mcts.glocal_rh import PathCommit
from greed_coop_mcts.meeting_rh import MeetingStats, run_meeting
from greed_coop_mcts.midgame_net import MidStageStep, MidgamePolicy, StageHorizonNet
from greed_coop_mcts.pgcp import ProgressState
from greed_coop_mcts.rule_obs import Pose
from greed_coop_mcts.stage_net import StageSelector
from greed_coop_mcts.rule_system import RealtimeRuleSystem
from greed_coop_mcts.urgent_tasks import is_urgent, parse_remaining_time

Cell = Tuple[int, int]


def stage_search_enabled() -> bool:
    return str(os.environ.get("GREED_MIDGAME_STAGE_SEARCH", "")).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def stage_search_k() -> int:
    return max(2, int(os.environ.get("GREED_MIDGAME_STAGE_K", "8") or 8))


def _manh(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


@dataclass
class WindowSnap:
    done: int = 0
    stall: int = 0
    sum_manh_busy: float = 0.0
    sum_streak: float = 0.0
    urgent_done_ontime: int = 0
    urgent_timeout: int = 0
    stage_goal_hits: int = 0
    n_agents: int = 1


def fleet_window_snap(
    *,
    names: Sequence[str],
    poses: Dict[str, Pose],
    goals: Dict[str, Cell],
    carrying: Dict[str, dict],
    assigned: Dict[str, dict],
    blocked_streak: Dict[str, int],
    done: int,
    stall: int,
    stage_goals: Optional[Dict[str, Cell]] = None,
) -> WindowSnap:
    busy = set(carrying) | set(assigned)
    sum_manh = 0.0
    for n in busy:
        cur = poses[n][:2]
        g = goals.get(n, cur)
        sum_manh += float(_manh(cur, g))
    hits = 0
    if stage_goals:
        for n in names:
            cur = poses[n][:2]
            sg = stage_goals.get(n, cur)
            if _manh(cur, sg) <= 1:
                hits += 1
    return WindowSnap(
        done=int(done),
        stall=int(stall),
        sum_manh_busy=float(sum_manh),
        sum_streak=float(sum(int(blocked_streak.get(n, 0)) for n in names)),
        stage_goal_hits=int(hits),
        n_agents=max(1, len(names)),
    )


def heuristic_H(
    snap0: WindowSnap,
    snap1: WindowSnap,
    *,
    delta_urgent_done_ontime: int = 0,
    delta_urgent_timeout: int = 0,
) -> float:
    """Meeting-window heuristic — maximize."""
    d_done = float(snap1.done - snap0.done)
    d_manh = float(snap0.sum_manh_busy - snap1.sum_manh_busy)
    # Normalize manh drop by busy scale.
    manh_term = 0.5 * (d_manh / max(10.0, snap0.sum_manh_busy + 1.0))
    hit0 = float(snap0.stage_goal_hits) / float(snap0.n_agents)
    hit1 = float(snap1.stage_goal_hits) / float(snap1.n_agents)
    h = (
        3.0 * d_done
        + 5.0 * float(delta_urgent_done_ontime)
        - 8.0 * float(delta_urgent_timeout)
        + 1.0 * (hit1 - hit0 + hit1)  # absolute hit rate + improvement
        + manh_term
    )
    if d_done <= 0 and float(snap1.stall) > float(snap0.stall):
        h -= 0.5
    return float(h)


def _roll_commits(
    *,
    names: List[str],
    poses: Dict[str, Pose],
    commits: Dict[str, PathCommit],
    stage_goals: Dict[str, Cell],
    goals: Dict[str, Cell],
    carrying: Dict[str, dict],
    assigned: Dict[str, dict],
    blocked_streak: Dict[str, int],
    force_stay: Set[str],
    unload_pad_fn,
    horizon: int,
    done: int,
    stall: int,
    now: int,
) -> Tuple[WindowSnap, int, int]:
    """Lightweight commit follow for ``horizon`` ticks; estimate completions."""
    pos = {n: poses[n][:2] for n in names}
    cells = {
        n: list(commits[n].cells) if n in commits and commits[n].cells else []
        for n in names
    }
    carry = {n: dict(carrying[n]) for n in carrying}
    assign = {n: dict(assigned[n]) for n in assigned}
    done_i = int(done)
    urg_done = 0
    urg_to = 0
    stall_i = int(stall)

    for _t in range(int(horizon)):
        # Conflict-free: higher streak first, else name.
        order = sorted(
            names,
            key=lambda n: (-int(blocked_streak.get(n, 0)), n),
        )
        claimed: Set[Cell] = set()
        for n in order:
            cur = pos[n]
            if n in force_stay or not cells[n]:
                nxt = cur
            else:
                nxt = cells[n].pop(0)
                if nxt in claimed:
                    nxt = cur
            claimed.add(nxt)
            pos[n] = nxt

            # Optimistic pickup.
            if n in assign and n not in carry:
                task = assign[n]
                # near any goal that matches pickup side — use task start if present
                g = goals.get(n, cur)
                if _manh(nxt, g) <= 1:
                    carry[n] = dict(task)
                    assign.pop(n, None)

            # Optimistic unload.
            if n in carry:
                pads = []
                try:
                    pads = list(unload_pad_fn(str(carry[n].get("destination") or "")))
                except Exception:  # noqa: BLE001
                    pads = []
                if any(_manh(nxt, p) <= 1 for p in pads):
                    task = carry.pop(n)
                    done_i += 1
                    if is_urgent(task):
                        rt = parse_remaining_time(task.get("remaining_time"))
                        # on-time if remaining budget still positive-ish
                        if rt is None or int(rt) >= int(now) + _t:
                            urg_done += 1
                        else:
                            urg_to += 1

        if done_i <= done and _t > horizon // 3:
            stall_i += 1

    # Urgent still carrying past deadline in this window → timeout risk.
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

    hits = 0
    for n in names:
        sg = stage_goals.get(n, pos[n])
        if _manh(pos[n], sg) <= 1:
            hits += 1
    busy = set(carry) | set(assign)
    sum_manh = 0.0
    for n in busy:
        sum_manh += float(_manh(pos[n], goals.get(n, pos[n])))

    snap1 = WindowSnap(
        done=done_i,
        stall=stall_i,
        sum_manh_busy=sum_manh,
        sum_streak=float(sum(int(blocked_streak.get(n, 0)) for n in names)),
        stage_goal_hits=hits,
        n_agents=max(1, len(names)),
        urgent_done_ontime=urg_done,
        urgent_timeout=urg_to,
    )
    return snap1, urg_done, urg_to


@dataclass
class StageSearchResult:
    contracts: dict
    commits: dict
    pri: dict
    desired: dict
    H: float
    H_meet: float
    H_greedy: float
    kind: str
    steps: List[MidStageStep] = field(default_factory=list)
    progress: Optional[ProgressState] = None


def _temp_policy(
    net: StageHorizonNet,
    *,
    explore: bool,
    temperature: float,
    meet_id: int,
) -> MidgamePolicy:
    pol = MidgamePolicy(
        net,
        device=str(next(net.parameters()).device) if list(net.parameters()) else "cpu",
        explore=explore,
        record=True,
        temperature=float(temperature),
        mid_done_frac=1.01,
    )
    pol._meet_id = int(meet_id)
    return pol


def search_one_meeting(
    *,
    t: int,
    names: List[str],
    poses: Dict[str, Pose],
    goals: Dict[str, Cell],
    blocked: Set[Cell],
    force_stay: Set[str],
    carrying: Dict[str, dict],
    assigned: Dict[str, dict],
    blocked_streak: Dict[str, int],
    wait_pri: Dict[str, float],
    rule_sys: RealtimeRuleSystem,
    stage_sel: StageSelector,
    region_cap: Dict,
    existing_commits: dict,
    meet_w: int,
    stall: int,
    remaining: Optional[int],
    progress: ProgressState,
    home: Dict[str, Cell],
    last_unload_pad: Dict[str, Cell],
    near_pad_deg2: int,
    urgent_agents: Set[str],
    remaining_time: Dict[str, int],
    assign_policy,
    midgame_pol: MidgamePolicy,
    pickups: Sequence[Cell],
    dropoffs: Sequence[Cell],
    done: int,
    total: int,
    unload_pad_fn,
    k: Optional[int] = None,
    stats: Optional[MeetingStats] = None,
) -> StageSearchResult:
    """K-candidate Meeting search; returns best plan + recorded steps."""
    k = int(k if k is not None else stage_search_k())
    net = midgame_pol.net
    meet_id = int(getattr(midgame_pol, "_meet_id", 0))
    snap0 = fleet_window_snap(
        names=names,
        poses=poses,
        goals=goals,
        carrying=carrying,
        assigned=assigned,
        blocked_streak=blocked_streak,
        done=done,
        stall=stall,
    )
    progress0 = copy.deepcopy(progress)

    # Candidate specs: (kind, explore, temp)
    specs: List[Tuple[str, Optional[bool], float]] = [
        ("meet", None, 1.0),  # StageNet only
        ("greedy", False, 1.0),
    ]
    while len(specs) < k:
        specs.append(("sample", True, float(getattr(midgame_pol, "temperature", 1.25))))

    best: Optional[StageSearchResult] = None
    all_cands: List[StageSearchResult] = []
    h_meet = -1e18
    h_greedy = -1e18
    dummy_stats = MeetingStats()

    for kind, explore, temp in specs[:k]:
        progress_k = copy.deepcopy(progress0)
        if kind == "meet":
            joint = None
            pol_rec = None
        else:
            pol_rec = _temp_policy(
                net, explore=bool(explore), temperature=temp, meet_id=meet_id
            )
            joint = pol_rec
        contracts, commits, pri, desired = run_meeting(
            t=t,
            names=names,
            poses=poses,
            goals=goals,
            blocked=blocked,
            force_stay=force_stay,
            carrying=set(carrying),
            assigned=set(assigned),
            blocked_streak=blocked_streak,
            wait_pri=wait_pri,
            rule_sys=rule_sys,
            stage_sel=stage_sel,
            region_cap=region_cap,
            existing_commits=existing_commits,
            meet_w=meet_w,
            stall=int(stall),
            remaining=remaining,
            stats=dummy_stats,
            progress=progress_k,
            home=home,
            last_unload_pad=last_unload_pad,
            near_pad_deg2=near_pad_deg2,
            urgent_agents=urgent_agents,
            remaining_time=remaining_time,
            assign_policy=assign_policy,
            joint_policy=joint,
            pickups=pickups,
            dropoffs=dropoffs,
            done=int(done),
            total=int(total),
        )
        # stage_goals ≈ commit goals
        stage_goals = {
            n: (commits[n].goal if n in commits else goals.get(n, poses[n][:2]))
            for n in names
        }
        snap1, urg_d, urg_t = _roll_commits(
            names=names,
            poses=poses,
            commits=copy.deepcopy(commits),
            stage_goals=stage_goals,
            goals=goals,
            carrying=carrying,
            assigned=assigned,
            blocked_streak=blocked_streak,
            force_stay=force_stay,
            unload_pad_fn=unload_pad_fn,
            horizon=int(meet_w),
            done=int(done),
            stall=int(stall),
            now=int(t),
        )
        h = heuristic_H(
            snap0,
            snap1,
            delta_urgent_done_ontime=urg_d,
            delta_urgent_timeout=urg_t,
        )
        if kind == "meet":
            h_meet = h
        if kind == "greedy":
            h_greedy = h
        steps = []
        if pol_rec is not None:
            steps = [
                s
                for s in pol_rec.rollout.steps
                if int(getattr(s, "meet_endpoint_id", -1)) >= 0
            ]
        cand = StageSearchResult(
            contracts=contracts,
            commits=commits,
            pri=pri,
            desired=desired,
            H=float(h),
            H_meet=0.0,
            H_greedy=0.0,
            kind=str(kind),
            steps=steps,
            progress=progress_k,
        )
        all_cands.append(cand)
        if best is None or cand.H > best.H:
            best = cand

    assert best is not None
    # Prefer midgame-labeled candidate if within 0.05 of best H (for AWAC dump).
    mid_cands = [c for c in all_cands if c.kind != "meet" and c.steps]
    if best.kind == "meet" and mid_cands:
        best_mid = max(mid_cands, key=lambda c: c.H)
        if best_mid.H >= best.H - 0.05:
            best = best_mid
    best.H_meet = float(h_meet if h_meet > -1e17 else best.H)
    best.H_greedy = float(h_greedy if h_greedy > -1e17 else best.H)
    if stats is not None:
        stats.n_meetings += 1
    return best
