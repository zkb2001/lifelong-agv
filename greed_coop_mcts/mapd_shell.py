"""MAPD shell helpers: claim, goals, pickup/unload, apply, evacuate."""
from __future__ import annotations

from typing import Dict, List, Set

from greed_coop_mcts.grid_util import (
    Cell,
    pickup_approach as _pickup_approach,
    neighbors4 as _neighbors4,
    manh as _manh,
)
from greed_coop_mcts.meeting_rh import (
    collect_busy_path,
    idle_clear_goal,
    should_idle_corridor_clear,
)
from greed_coop_mcts.motion import pitch_for_step, turn_pitch_chain
from greed_coop_mcts.pgcp import effective_fleet_cap

def claim(ctx):
    names = ctx.names
    assigned = ctx.assigned
    carrying = ctx.carrying
    loaded = ctx.loaded
    approach_station = ctx.approach_station
    queues = ctx.queues
    pickups = ctx.pickups
    pose = ctx.pose
    blocked = ctx.blocked
    serial_mode = ctx.serial_mode
    now = ctx.now
    claim_freeze_until = ctx.claim_freeze_until
    facn = ctx.facn
    extreme_pack = ctx.extreme_pack
    progress = ctx.progress
    base_fleet_busy = ctx.base_fleet_busy
    _pack_k_cap = ctx._pack_k_cap
    last_unload_pad = ctx.last_unload_pad
    _spath = ctx._spath

    def _endgame_hold():
        return ctx.endgame_hold()

    from greed_coop_mcts.urgent_tasks import (
        claim_sort_key,
        is_urgent,
        parse_remaining_time,
        pick_claim_task,
    )

    free_agvs = [
        n
        for n in names
        if n not in assigned and n not in carrying and not loaded[n]
    ]
    for st, agv in list(approach_station.items()):
        if agv not in assigned:
            approach_station.pop(st, None)
    occupied_stations = set(approach_station.keys())
    busy = len(carrying) + len(assigned)
    # Cap approachers so carriers keep right-of-way (state-based, not map-typed).
    # FACN sets base_fleet_busy; busy_pulse can still temporarily lower it.
    fleet_cap = effective_fleet_cap(
        base_fleet_busy, progress, n_agents=len(names)
    )
    # Flood floor: ONLY mild-pack SH17-class (n≤9, near>80, obs<150).
    # Synth-hard packing (obs≳150) deadlocks when forced to K≥7.
    flood = (
        facn is not None
        and int(getattr(facn, "near_pad_deg2", 0) or 0) > 80
        and len(names) <= 9
        and (not extreme_pack)
    )
    if flood:
        fleet_cap = max(int(fleet_cap), min(7, len(names)))
    if serial_mode:
        fleet_cap = 1
    elif _pack_k_cap is not None:
        fleet_cap = min(int(fleet_cap), int(_pack_k_cap))
    # Keep classic approacher cap unless FACN explicitly raised Δ.
    if flood:
        max_assigned = min(3, max(2, int(fleet_cap) - len(carrying)))
    elif facn is not None and int(getattr(facn, "delta", 0) or 0) > 0:
        max_assigned = min(
            max(3, int(fleet_cap) // 2),
            max(2, int(fleet_cap) - len(carrying)),
        )
    else:
        max_assigned = min(3, max(2, int(fleet_cap) - len(carrying)))

    n_urg_pend = 0
    n_urg_queued = 0
    for _st, _q in queues.items():
        n_urg_queued += sum(1 for _t in (_q or ()) if is_urgent(_t))
        if not _q or _st in occupied_stations:
            continue
        _t = pick_claim_task(_q)
        if _t and is_urgent(_t):
            n_urg_pend += 1
    pol = getattr(ctx, "assign_policy", None)
    # Pulsed freeze after stall-drop (not permanent — avoids starvation).
    if now < int(claim_freeze_until):
        return
    # Hard endgame: keep only inflight work — no new claims while busy.
    if _endgame_hold() and (carrying or assigned):
        return
    # SLA: one extra approacher slot when Urgent work is waiting.
    if n_urg_pend > 0 and not serial_mode:
        max_assigned = min(
            len(names),
            max(
                int(max_assigned) + 1,
                min(4, max(2, int(fleet_cap) - len(carrying))),
            ),
        )

    slots = min(
        len(free_agvs),
        max(0, int(fleet_cap) - int(busy)),
        max(0, int(max_assigned) - len(assigned)),
    )
    # Steal path may still run with no free AGVs when Urgent is pending.
    pol = getattr(ctx, "assign_policy", None)
    imitate = bool(pol is not None and getattr(pol, "imitate_rule", False))
    if (slots <= 0 or not free_agvs) and n_urg_pend <= 0:
        if pol is None or imitate:
            return
        if n_urg_queued <= 0:
            return

    use_ai = bool(getattr(ctx, "use_ai_assign", False))
    pure_ai = bool(
        getattr(ctx, "assign_policy", None) is not None
        and getattr(getattr(ctx, "assign_policy", None), "pure_ai", False)
    )
    if use_ai:
        from greed_coop_mcts.task_assign import (
            dad_should_defer_normal,
            dest_load_counts,
            match_claims,
            should_fallback_greedy,
            should_force_urgent,
            steal_assignee_for_urgent,
        )

        total = int(getattr(ctx, "total", 0) or 0)
        done = int(getattr(ctx, "done", 0) or 0)
        stall = int(getattr(ctx, "stall", 0) or 0)
        # Pure AI never falls back to rule D-TP / greedy claim.
        if (not pure_ai) and should_fallback_greedy(
            stall=stall,
            done=done,
            total=total,
            serial_mode=bool(serial_mode),
            urgent_pending=int(n_urg_pend),
        ):
            use_ai = False
        else:
            cands = []
            for st in sorted(queues.keys()):
                if not queues.get(st):
                    continue
                if st in occupied_stations:
                    continue
                pad = pickups.get(st)
                if not pad:
                    continue
                door = _pickup_approach(pad)
                if door in blocked:
                    continue
                task = pick_claim_task(queues[st])
                if not task:
                    continue
                dest = str(task.get("destination") or task.get("end_point") or "")
                cands.append((st, task, door, dest))
            # Pure AI: do not pre-order by claim_sort_key (net ranks).
            if not pure_ai:
                cands.sort(
                    key=lambda row: claim_sort_key(row[1], row[0], now=int(now))
                )
            urg_cands = [c for c in cands if is_urgent(c[1])]
            # Hidden Urgent behind a Normal approacher (same station, not dequeued).
            if getattr(ctx, "assign_policy", None) is not None:
                for st, q in queues.items():
                    if st not in occupied_stations or not q:
                        continue
                    if any(c[0] == st for c in urg_cands):
                        continue
                    task = pick_claim_task(q)
                    if not task or not is_urgent(task):
                        continue
                    pad = pickups.get(st)
                    if not pad:
                        continue
                    door = _pickup_approach(pad)
                    if door in blocked:
                        continue
                    dest = str(
                        task.get("destination") or task.get("end_point") or ""
                    )
                    urg_cands.append((st, task, door, dest))
            occupied = {pose[n][:2] for n in names if n in pose}
            heat = None
            rule_sys = getattr(ctx, "rule_sys", None)
            if rule_sys is not None:
                heat = getattr(rule_sys, "last_conflict_heat", None)
            dest_load = dest_load_counts(carrying=carrying, assigned=assigned)
            unload_fn = getattr(ctx, "unload_pads", None)
            pads_map = {}
            if callable(unload_fn):
                for _st, _task, _door, dest in cands:
                    if dest and dest not in pads_map:
                        try:
                            pads_map[dest] = list(unload_fn(dest) or [])
                        except Exception:  # noqa: BLE001
                            pads_map[dest] = []

            # When learned / pure assign policy is active, skip rule steal.
            if urg_cands and assigned and (
                getattr(ctx, "assign_policy", None) is None
                or (
                    getattr(getattr(ctx, "assign_policy", None), "imitate_rule", False)
                    and not pure_ai
                )
            ):
                steals = steal_assignee_for_urgent(
                    free_agvs=free_agvs,
                    assigned=assigned,
                    pose=pose,
                    urgent_cands=urg_cands,
                    spath=_spath,
                    approach_station=approach_station,
                    now=int(now),
                    min_gain=(
                        1
                        if getattr(ctx, "assign_policy", None) is not None
                        else 5
                    ),
                    early_steal=getattr(ctx, "assign_policy", None) is not None,
                    blocked=set(blocked),
                    occupied=occupied,
                    conflict_heat=heat,
                    dropoffs=getattr(ctx, "dropoffs", None) or {},
                    dest_load=dest_load,
                    unload_pads=pads_map,
                )
                for agv, st, task, _stolen_st, stolen_task in steals:
                    if agv not in assigned:
                        continue
                    # Claim never dequeues until pickup — just drop Normal assignee;
                    # the Normal task remains in its station queue.
                    del stolen_task  # kept in queue; silence unused
                    assigned.pop(agv, None)
                    for _k, _v in list(approach_station.items()):
                        if _v == agv:
                            approach_station.pop(_k, None)
                            occupied_stations.discard(_k)
                    assigned[agv] = dict(task)
                    last_unload_pad.pop(agv, None)
                    approach_station[st] = agv
                    occupied_stations.add(st)
                    busy = len(carrying) + len(assigned)
                    ctx.n_ai_assign = int(getattr(ctx, "n_ai_assign", 0) or 0) + 1
                    ctx.n_urgent_steal = (
                        int(getattr(ctx, "n_urgent_steal", 0) or 0) + 1
                    )
                    cands = [c for c in cands if c[0] != st]
                    free_agvs = [
                        n
                        for n in names
                        if n not in assigned
                        and n not in carrying
                        and not loaded[n]
                    ]
                slots = min(
                    len(free_agvs),
                    max(0, int(fleet_cap) - int(busy)),
                    max(0, int(max_assigned) - len(assigned)),
                )

            pol = getattr(ctx, "assign_policy", None)
            dest_load = dest_load_counts(carrying=carrying, assigned=assigned)
            busy_ratio = float(busy) / float(max(1, len(names)))
            # Safety layer (AI stack): Normal approacher yields only if Urgent
            # is already tight / ETA>slack. Does not touch Meeting-RH.
            if pol is not None:
                drops = getattr(ctx, "dropoffs", None) or {}
                for st, q in list(queues.items()):
                    if st not in occupied_stations or not q:
                        continue
                    task = pick_claim_task(q)
                    if not task or not is_urgent(task):
                        continue
                    agv = approach_station.get(st)
                    if not agv or agv not in assigned:
                        continue
                    if is_urgent(assigned.get(agv) or {}):
                        continue
                    pad = pickups.get(st)
                    if not pad:
                        continue
                    door = _pickup_approach(pad)
                    dest = str(task.get("destination") or task.get("end_point") or "")
                    dproxy = drops[dest] if dest in drops else door
                    assigned.pop(agv, None)
                    approach_station.pop(st, None)
                    occupied_stations.discard(st)
                    assigned[agv] = dict(task)
                    last_unload_pad.pop(agv, None)
                    approach_station[st] = agv
                    occupied_stations.add(st)
                    busy = len(carrying) + len(assigned)
                    ctx.n_urgent_steal = (
                        int(getattr(ctx, "n_urgent_steal", 0) or 0) + 1
                    )
                    ctx.n_ai_assign = int(getattr(ctx, "n_ai_assign", 0) or 0) + 1
                    cands = [c for c in cands if c[0] != st]
                    dest_load = dest_load_counts(
                        carrying=carrying, assigned=assigned
                    )
            # Learned / pure net path (not the rule-imitating oracle teacher).
            if pol is not None and (
                pure_ai or (not getattr(pol, "imitate_rule", False) and cands)
            ):
                steal_cands = list(cands)
                for st, q in queues.items():
                    if st not in occupied_stations or not q:
                        continue
                    if any(c[0] == st for c in steal_cands):
                        continue
                    pad = pickups.get(st)
                    if not pad:
                        continue
                    door = _pickup_approach(pad)
                    if door in blocked:
                        continue
                    task = pick_claim_task(q)
                    if not task or not is_urgent(task):
                        continue
                    dest = str(task.get("destination") or task.get("end_point") or "")
                    steal_cands.append((st, task, door, dest))
                if steal_cands or pure_ai:
                    pol_slots = max(0, int(slots))
                    pairs = (
                        pol.match(
                            free_agvs=free_agvs,
                            candidates=steal_cands,
                            pose=pose,
                            spath=_spath,
                            dest_load=dest_load,
                            slots=pol_slots,
                            dropoffs=getattr(ctx, "dropoffs", None) or {},
                            now=int(now),
                            release_t=0,
                            busy_ratio=busy_ratio,
                            assigned=assigned,
                            approach_station=approach_station,
                            blocked=set(blocked),
                            occupied=occupied,
                            conflict_heat=heat,
                            unload_pads=pads_map,
                            n_urg_queued=int(n_urg_queued),
                            serial_mode=bool(serial_mode),
                        )
                        if steal_cands
                        else []
                    )
                    for agv, st, task in pairs:
                        if busy >= int(fleet_cap) and agv not in assigned:
                            break
                        if agv in assigned:
                            if is_urgent(assigned.get(agv) or {}):
                                continue
                            assigned.pop(agv, None)
                            for _k, _v in list(approach_station.items()):
                                if _v == agv:
                                    approach_station.pop(_k, None)
                                    occupied_stations.discard(_k)
                            ctx.n_urgent_steal = (
                                int(getattr(ctx, "n_urgent_steal", 0) or 0) + 1
                            )
                            busy = len(carrying) + len(assigned)
                        elif agv not in free_agvs:
                            continue
                        if len(assigned) >= int(max_assigned) and agv not in assigned:
                            break
                        assigned[agv] = dict(task)
                        last_unload_pad.pop(agv, None)
                        approach_station[st] = agv
                        occupied_stations.add(st)
                        if agv in free_agvs:
                            free_agvs.remove(agv)
                        busy = len(carrying) + len(assigned)
                        ctx.n_ai_assign = int(getattr(ctx, "n_ai_assign", 0) or 0) + 1
                    return

            if pure_ai:
                return

            if slots > 0 and free_agvs and cands:
                defer_normal = False
                if urg_cands:
                    defer_normal = dad_should_defer_normal(
                        urgent_cands=urg_cands,
                        free_agvs=free_agvs,
                        pose=pose,
                        spath=_spath,
                        now=int(now),
                        conflict_heat=heat,
                        blocked=set(blocked),
                        occupied=occupied,
                        serial_mode=bool(serial_mode),
                    )
                    if defer_normal:
                        ctx.n_dad_defer = (
                            int(getattr(ctx, "n_dad_defer", 0) or 0) + 1
                        )
                residual_fn = getattr(ctx, "assign_residual_fn", None)
                if pol is not None and hasattr(pol, "_sim_residual"):
                    sim_fn = pol._sim_residual
                    rank_fn = residual_fn

                    def residual_fn(  # noqa: F811
                        *,
                        _rank=rank_fn,
                        _sim=sim_fn,
                        **kw,
                    ) -> float:
                        extra = float(_rank(**kw)) if _rank is not None else 0.0
                        return extra + float(_sim(**kw))

                pace_fn = getattr(ctx, "pace_fn", None)
                pairs = match_claims(
                    free_agvs=free_agvs,
                    candidates=cands,
                    pose=pose,
                    spath=_spath,
                    dest_load=dest_load,
                    slots=slots,
                    dropoffs=getattr(ctx, "dropoffs", None) or {},
                    now=int(now),
                    release_t=0,
                    blocked=set(blocked),
                    occupied=occupied,
                    conflict_heat=heat,
                    unload_pads=pads_map,
                    defer_normal=bool(defer_normal),
                    residual_fn=residual_fn,
                    pace_fn=pace_fn,
                )
                for agv, st, task in pairs:
                    if agv not in free_agvs:
                        continue
                    if busy >= int(fleet_cap) or len(assigned) >= int(
                        max_assigned
                    ):
                        break
                    assigned[agv] = dict(task)
                    last_unload_pad.pop(agv, None)
                    approach_station[st] = agv
                    free_agvs.remove(agv)
                    busy += 1
                    ctx.n_ai_assign = int(getattr(ctx, "n_ai_assign", 0) or 0) + 1
                if (
                    pol is not None
                    and getattr(pol, "dump_il", False)
                    and pairs
                    and hasattr(pol, "_dump_pairs")
                ):
                    try:
                        pol._dump_pairs(
                            pairs,
                            free_agvs=list(free_agvs) + [p[0] for p in pairs],
                            assigned=assigned,
                            candidates=cands,
                            pose=pose,
                            spath=_spath,
                            dest_load=dest_load,
                            dropoffs=getattr(ctx, "dropoffs", None) or {},
                            now=int(now),
                            release_t=0,
                            blocked=set(blocked),
                            occupied=occupied,
                            conflict_heat=heat,
                            unload_pads=pads_map,
                            slots=int(slots),
                        )
                    except Exception:  # noqa: BLE001
                        pass
            return

    if slots <= 0 or not free_agvs:
        return

    station_order = sorted(
        queues.keys(),
        key=lambda st: claim_sort_key(
            pick_claim_task(queues[st]) or {}, st, now=int(now)
        )
        if queues.get(st)
        else (1, 1e9, st),
    )
    for st in station_order:
        if not free_agvs:
            break
        if busy >= int(fleet_cap):
            break
        if len(assigned) >= int(max_assigned):
            break
        if not queues.get(st):
            continue
        if st in occupied_stations:
            continue
        pad = pickups.get(st)
        if not pad:
            continue
        door = _pickup_approach(pad)
        if door in blocked:
            continue
        task = pick_claim_task(queues[st])
        if not task:
            continue
        from greed_coop_mcts.task_assign import path_congestion

        occ = {pose[n][:2] for n in names if n in pose}

        def _greedy_key(n: str):
            a = pose[n][:2]
            a_c = (int(a[0]), int(a[1]))
            d_c = (int(door[0]), int(door[1]))
            cong = path_congestion(
                a_c, d_c, blocked=set(blocked), occupied=occ - {a_c}
            )
            return (_spath(a, door) + cong, n)

        agv = min(free_agvs, key=_greedy_key)
        assigned[agv] = dict(task)
        last_unload_pad.pop(agv, None)
        approach_station[st] = agv
        free_agvs.remove(agv)
        busy += 1

def goals_and_priority(ctx):
    names = ctx.names
    pose = ctx.pose
    escape_goal = ctx.escape_goal
    escape_ttl = ctx.escape_ttl
    carrying = ctx.carrying
    assigned = ctx.assigned
    force_stay = ctx.force_stay
    home = ctx.home
    pickups = ctx.pickups
    dropoffs = ctx.dropoffs
    free = ctx.free
    use_rrsc = ctx.use_rrsc
    stall = ctx.stall
    blocked_streak = ctx.blocked_streak
    total = ctx.total
    done = ctx.done
    blocked = ctx.blocked
    rule_sys = ctx.rule_sys
    unload_pads = ctx.unload_pads
    _spath = ctx._spath
    goals: Dict[str, Cell] = {}
    hot: Set[Cell] = set()
    for pad in pickups.values():
        hot.add(_pickup_approach(pad))
    for dname in dropoffs:
        hot.update(unload_pads(dname))

    for n in names:
        cell = pose[n][:2]
        if n in escape_goal and escape_ttl.get(n, 0) > 0:
            goals[n] = escape_goal[n]
            continue
        if n in carrying:
            task = carrying[n]
            pads = unload_pads(str(task.get("destination") or ""))
            # Prefer unload cells not occupied by idles (avoids pad camping).
            idle_occ = {
                pose[a][:2]
                for a in names
                if a not in carrying and a not in assigned and a not in force_stay
            }
            goals[n] = (
                min(
                    pads,
                    key=lambda c: (
                        1 if c in idle_occ else 0,
                        _spath(cell, c),
                        c,
                    ),
                )
                if pads
                else cell
            )
        elif n in assigned:
            task = assigned[n]
            st = str(task.get("start_point") or "")
            pad = pickups.get(st)
            goals[n] = _pickup_approach(pad) if pad else cell
        else:
            park = home.get(n, cell)
            if cell in hot:
                cands = [
                    c for c in _neighbors4(cell) if c in free and c not in hot
                ]
                goals[n] = (
                    min(cands, key=lambda c: (_manh(c, park), c))
                    if cands
                    else park
                )
            else:
                goals[n] = park
    # Congestion: rewrite idle goals off busy corridors (state-triggered).
    if use_rrsc and should_idle_corridor_clear(
        stall=stall,
        carrying=set(carrying),
        blocked_streak=blocked_streak,
        remaining=int(total) - int(done),
    ):
        busy_names = set(carrying) | set(assigned)
        if busy_names and rule_sys is not None:
            bpath = collect_busy_path(
                names=names,
                poses=pose,
                goals=goals,
                blocked=blocked,
                busy=busy_names,
                rule_sys=rule_sys,
            )
            occ = {pose[a][:2] for a in names}
            for n in names:
                if n in busy_names or n in force_stay:
                    continue
                cur = pose[n][:2]
                # Do not park idle onto a cell within PAD_EVICT of any unload goal.
                g = idle_clear_goal(
                    cur=cur,
                    home=home.get(n, cur),
                    busy_path=bpath,
                    blocked=blocked,
                    occupied=occ - {cur},
                )
                near_pad = any(
                    _manh(g, goals[c]) <= 3 for c in carrying if c in goals
                )
                goals[n] = home.get(n, cur) if near_pad and home.get(n, cur) not in bpath else g
    return goals

def assign_escape(ctx):
    names = ctx.names
    pose = ctx.pose
    free = ctx.free
    force_stay = ctx.force_stay
    carrying = ctx.carrying
    assigned = ctx.assigned
    wait_pri = ctx.wait_pri
    escape_goal = ctx.escape_goal
    escape_ttl = ctx.escape_ttl
    face_commit = ctx.face_commit
    now = ctx.now
    _spath = ctx._spath
    occupied = {pose[n][:2] for n in names}
    free_cells = sorted(c for c in free if c not in occupied)
    if not free_cells:
        return
    for n in names:
        if n in force_stay:
            continue
        # Idle / blocked agents escape earlier; carriers only if long wait.
        if n in carrying and wait_pri.get(n, 0) < 80:
            continue
        if n in assigned and wait_pri.get(n, 0) < 40:
            continue
        cell = pose[n][:2]
        # Idle: leave hot zones; busy: short detour then resume goal.
        if n in carrying or n in assigned:
            near = sorted(
                free_cells,
                key=lambda c: (_spath(cell, c), hash((n, c, now))),
            )
            # pick a cell 3..8 steps away (not map-far parking exile)
            pick = near[min(len(near) - 1, 6)] if near else cell
            escape_goal[n] = pick
            escape_ttl[n] = 12
        else:
            far = max(
                free_cells, key=lambda c: (_spath(cell, c), hash((n, c, now)))
            )
            escape_goal[n] = far
            escape_ttl[n] = 30
        face_commit.pop(n, None)

def try_pickup_rise(ctx):
    assigned = ctx.assigned
    pickups = ctx.pickups
    pose = ctx.pose
    queues = ctx.queues
    loaded = ctx.loaded
    dest = ctx.dest
    tid = ctx.tid
    carrying = ctx.carrying
    last_unload_pad = ctx.last_unload_pad
    approach_station = ctx.approach_station
    wait_pri = ctx.wait_pri
    force_stay = ctx.force_stay
    _last_cell = ctx._last_cell
    _last_pitch = ctx._last_pitch
    for agv, task in list(assigned.items()):
        st = str(task.get("start_point") or "")
        pad = pickups.get(st)
        if not pad:
            continue
        door = _pickup_approach(pad)
        cell = pose[agv][:2]
        if cell != door:
            continue
        last = _last_cell(agv)
        if last != door:
            continue
        if _last_pitch(agv) != int(pose[agv][2]) % 360:
            continue
        q = list(queues.get(st) or [])
        tid_s = str(task.get("task_id") or "")
        # Urgent promote may claim mid-queue — remove by task_id, not FIFO head.
        rm_i = next(
            (
                i
                for i, t in enumerate(q)
                if str(t.get("task_id") or "") == tid_s
            ),
            None,
        )
        if rm_i is None:
            continue
        q.pop(int(rm_i))
        if not q:
            queues.pop(st, None)
        else:
            queues[st] = q
        pose[agv] = (door[0], door[1], _last_pitch(agv))
        loaded[agv] = True
        dest[agv] = str(task.get("destination") or "")
        tid[agv] = tid_s
        carrying[agv] = dict(task)
        assigned.pop(agv, None)
        last_unload_pad.pop(agv, None)
        approach_station.pop(st, None)
        wait_pri[agv] = 0.0
        force_stay.add(agv)

def try_unload(ctx):
    carrying = ctx.carrying
    pose = ctx.pose
    loaded = ctx.loaded
    dest = ctx.dest
    tid = ctx.tid
    done_seen = ctx.done_seen
    done = ctx.done
    last_unload_pad = ctx.last_unload_pad
    wait_pri = ctx.wait_pri
    force_stay = ctx.force_stay
    swap_retreat_n = ctx.swap_retreat_n
    path0_block_who = ctx.path0_block_who
    path0_block_ticks = ctx.path0_block_ticks
    unload_pads = ctx.unload_pads
    _last_cell = ctx._last_cell
    _last_pitch = ctx._last_pitch
    try:
        for agv, task in list(carrying.items()):
            pads = set(unload_pads(str(task.get("destination") or "")))
            cell = pose[agv][:2]
            if cell not in pads:
                continue
            last = _last_cell(agv)
            if last != cell:
                continue
            if _last_pitch(agv) != int(pose[agv][2]) % 360:
                continue
            tid_s = str(task.get("task_id") or "")
            pose[agv] = (cell[0], cell[1], _last_pitch(agv))
            loaded[agv] = False
            dest[agv] = ""
            tid[agv] = ""
            carrying.pop(agv, None)
            last_unload_pad[agv] = cell  # pad cell just vacated → egress priority
            wait_pri[agv] = 0.0
            force_stay.add(agv)
            if tid_s and tid_s not in done_seen:
                done_seen.add(tid_s)
                done += 1
                swap_retreat_n = 0
                path0_block_who = None
                path0_block_ticks = 0
                sla = getattr(ctx, "urgent_sla", None)
                if sla is not None:
                    try:
                        sla.on_complete(tid_s, t=int(getattr(ctx, "now", 0) or 0))
                    except Exception:
                        pass
    finally:
        ctx.done = done
        ctx.swap_retreat_n = swap_retreat_n
        ctx.path0_block_who = path0_block_who
        ctx.path0_block_ticks = path0_block_ticks

def apply_desired(ctx, desired: Dict[str, Cell]):
    pose = ctx.pose
    names = ctx.names
    face_commit = ctx.face_commit
    force_stay = ctx.force_stay
    wait_pri = ctx.wait_pri
    carrying = ctx.carrying
    assigned = ctx.assigned
    stall = ctx.stall
    move_blocked = ctx.move_blocked
    progressed = False
    new_pose = dict(pose)
    turned: Set[str] = set()

    for n in list(face_commit.keys()):
        pitch_c, ttl = face_commit[n]
        ttl -= 1
        if ttl <= 0:
            face_commit.pop(n, None)
        else:
            face_commit[n] = (pitch_c, ttl)

    serial_mode = bool(getattr(ctx, "serial_mode", False))
    serial_lead = getattr(ctx, "serial_lead", None)
    for n in names:
        # Allow non-lead serial evacuations even if marked force_stay (pad dwell).
        if n in force_stay and not (
            serial_mode
            and n != serial_lead
            and desired.get(n, pose[n][:2]) != pose[n][:2]
        ):
            wait_pri[n] = float(wait_pri[n]) + 1.0
            continue
        cur = pose[n][:2]
        pitch = int(pose[n][2]) % 360
        want = desired.get(n, cur)
        if want == cur:
            wait_pri[n] = float(wait_pri[n]) + 1.0
            continue
        need = pitch_for_step(cur, want)
        if need < 0:
            wait_pri[n] = float(wait_pri[n]) + 1.0
            continue
        if pitch != need:
            # Stall unlock: drop stale face lock so agents can reorient.
            if n in face_commit and face_commit[n][0] != need:
                if stall < 30 and face_commit[n][1] > 0:
                    wait_pri[n] = float(wait_pri[n]) + 1.0
                    continue
                face_commit.pop(n, None)
            chain = turn_pitch_chain(pitch, need)
            if chain:
                new_pose[n] = (cur[0], cur[1], int(chain[0]) % 360)
                turned.add(n)
                face_commit[n] = (need, 6 if stall >= 30 else 12)
                progressed = True
                wait_pri[n] = 0.0
            continue

    movers: Dict[str, Cell] = {}
    for n in names:
        if n in turned:
            continue
        if n in force_stay and not (
            serial_mode
            and n != serial_lead
            and desired.get(n, pose[n][:2]) != pose[n][:2]
        ):
            continue
        cur = pose[n][:2]
        pitch = int(new_pose[n][2]) % 360
        want = desired.get(n, cur)
        if want == cur:
            continue
        need = pitch_for_step(cur, want)
        if need >= 0 and pitch == need:
            movers[n] = want

    occ_owner: Dict[Cell, str] = {pose[n][:2]: n for n in names}
    final_move: Dict[str, Cell] = {}
    order = sorted(
        movers.keys(),
        key=lambda n: (
            -float(1e6 if n in carrying else 1e5 if n in assigned else 0)
            - wait_pri[n],
            n,
        ),
    )
    # Head-on (A→B, B→A) is INVALID under MAPD rules — yield lower priority.
    yield_stay: Set[str] = set()
    for n in order:
        if n in yield_stay:
            continue
        nxt = movers[n]
        cur = pose[n][:2]
        holder = occ_owner.get(nxt)
        if holder is None or holder == n or holder not in movers:
            continue
        if movers.get(holder) != cur:
            continue
        # Higher priority (earlier in order) proceeds; other yields (stay).
        yield_stay.add(holder)

    for n in order:
        if n in yield_stay:
            continue
        nxt = movers[n]
        cur = pose[n][:2]
        # Hard arena clamp — move_blocked may miss far rim if seal lags.
        if not (1 <= int(nxt[0]) <= 20 and 1 <= int(nxt[1]) <= 20):
            continue
        if nxt in move_blocked:
            continue
        holder = occ_owner.get(nxt)
        if holder is not None and holder != n:
            # Enter only if holder already committed to a *different* cell.
            # (Old check allowed A,B both final_move into same nxt.)
            vacating = (
                holder in final_move and final_move[holder] != nxt
            )
            if not vacating:
                continue
            # Block the illegal swap edge even if holder somehow queued.
            if final_move.get(holder) == cur:
                continue
        if occ_owner.get(cur) == n:
            del occ_owner[cur]
        occ_owner[nxt] = n
        final_move[n] = nxt

    for n, nxt in final_move.items():
        pitch = int(new_pose[n][2]) % 360
        new_pose[n] = (nxt[0], nxt[1], pitch)
        progressed = True
        wait_pri[n] = 0.0
        face_commit.pop(n, None)

    by_cell: Dict[Cell, List[str]] = {}
    for n in names:
        by_cell.setdefault(new_pose[n][:2], []).append(n)
    for cell, ags in by_cell.items():
        if len(ags) <= 1:
            continue
        natives = [n for n in ags if pose[n][:2] == cell]
        if natives:
            keep = sorted(
                natives,
                key=lambda n: (
                    -float(1e6 if n in carrying else 1e5 if n in assigned else 0)
                    - wait_pri[n],
                    n,
                ),
            )[0]
        else:
            keep = sorted(
                ags,
                key=lambda n: (
                    -float(1e6 if n in carrying else 1e5 if n in assigned else 0)
                    - wait_pri[n],
                    n,
                ),
            )[0]
        for n in ags:
            if n != keep:
                new_pose[n] = pose[n]

    for n in names:
        pose[n] = new_pose[n]
    return progressed

def release_approachers(ctx):
    assigned = ctx.assigned
    approach_station = ctx.approach_station
    wait_pri = ctx.wait_pri
    face_commit = ctx.face_commit
    escape_goal = ctx.escape_goal
    escape_ttl = ctx.escape_ttl
    """Drop approach claims; FIFO heads stay in queues (never popped)."""
    n_rel = 0
    for agv in list(assigned.keys()):
        task = assigned.pop(agv)
        st = str(task.get("start_point") or "")
        if approach_station.get(st) == agv:
            approach_station.pop(st, None)
        wait_pri[agv] = 0.0
        face_commit.pop(agv, None)
        escape_goal.pop(agv, None)
        escape_ttl.pop(agv, None)
        n_rel += 1
    return n_rel

def evacuate_blockers(ctx, *, ttl: int = 48):
    carrying = ctx.carrying
    pose = ctx.pose
    names = ctx.names
    force_stay = ctx.force_stay
    assigned = ctx.assigned
    free = ctx.free
    escape_goal = ctx.escape_goal
    escape_ttl = ctx.escape_ttl
    face_commit = ctx.face_commit
    now = ctx.now
    """Push non-carriers off carrier columns / clusters (multi-step escape).

    Neighbor-only idle_clear fails when the corridor is fully packed —
    every adjacent cell is occupied, so agents stay put. Far escape
    goals are required to break SH03-style vertical-throat livelocks.
    """
    if not carrying:
        return 0
    carrier_cells = {pose[n][:2] for n in carrying}
    carrier_cols = {c[0] for c in carrier_cells}
    occupied = {pose[n][:2] for n in names}
    free_pool = [c for c in free if c not in occupied]
    if not free_pool:
        return 0
    n_esc = 0
    for n in names:
        if n in carrying or n in force_stay:
            continue
        if n in escape_goal:
            continue  # keep plan_unblock targets when fused
        cell = pose[n][:2]
        on_col = cell[0] in carrier_cols
        near = min((_manh(cell, cc) for cc in carrier_cells), default=99)
        if not on_col and near > 2 and n not in assigned:
            continue
        if not free_pool:
            break
        dest_c = max(
            free_pool,
            key=lambda c: (
                0 if c[0] in carrier_cols else 1,
                min((_manh(c, cc) for cc in carrier_cells), default=0),
                -_manh(c, cell),
                hash((n, c, now)),
            ),
        )
        free_pool = [c for c in free_pool if c != dest_c]
        escape_goal[n] = dest_c
        escape_ttl[n] = int(ttl)
        face_commit.pop(n, None)
        n_esc += 1
    return n_esc
