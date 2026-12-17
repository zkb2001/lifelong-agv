"""Livelock unlock + serial-enter recovery tick."""
from __future__ import annotations

from typing import Set

from greed_coop_mcts.grid_util import (
    Cell,
    manh as _manh,
    bfs_path_cells as _bfs_path_cells,
)
from greed_coop_mcts.livelock_ai import plan_unblock

def tick_recovery(ctx):
    blocked = ctx.blocked
    move_blocked = ctx.move_blocked
    dist_cache = ctx.dist_cache
    base_fleet_busy = ctx.base_fleet_busy
    max_fleet_busy = ctx.max_fleet_busy
    _pre_serial_fleet = ctx._pre_serial_fleet
    serial_mode = ctx.serial_mode
    serial_lead = ctx.serial_lead
    serial_retreat_ttl = ctx.serial_retreat_ttl
    serial_stuck_ticks = ctx.serial_stuck_ticks
    serial_last_cell = ctx.serial_last_cell
    serial_ticks_since_unload = ctx.serial_ticks_since_unload
    serial_rotate_cool_until = ctx.serial_rotate_cool_until
    serial_reenter_cool_until = ctx.serial_reenter_cool_until
    serial_drain_from = ctx.serial_drain_from
    last_task_hold_t0 = ctx.last_task_hold_t0
    last_task_hold_best_manh = ctx.last_task_hold_best_manh
    now = ctx.now
    done = ctx.done
    total = ctx.total
    facn = ctx.facn
    _pack_k_cap = ctx._pack_k_cap
    mid_pack_futile_n = ctx.mid_pack_futile_n
    mid_pack_done_at_off = ctx.mid_pack_done_at_off
    mid_serial_ban_until = ctx.mid_serial_ban_until
    mid_pack_fuse_hits = ctx.mid_pack_fuse_hits
    mid_serial_sticky_done = ctx.mid_serial_sticky_done
    mid_sticky_upgrade_n = ctx.mid_sticky_upgrade_n
    serial_skip_apply = ctx.serial_skip_apply
    swap_retreat_n = ctx.swap_retreat_n
    path0_block_who = ctx.path0_block_who
    path0_block_ticks = ctx.path0_block_ticks
    is_synth = ctx.is_synth
    dense_maze = ctx.dense_maze
    serial_pack = ctx.serial_pack
    unlock_gated = ctx.unlock_gated
    lifelong_random = ctx.lifelong_random
    n_blocked_interior = ctx.n_blocked_interior
    names = ctx.names
    pose = ctx.pose
    carrying = ctx.carrying
    assigned = ctx.assigned
    home = ctx.home
    escape_goal = ctx.escape_goal
    escape_ttl = ctx.escape_ttl
    force_stay = ctx.force_stay
    face_commit = ctx.face_commit
    serial_skip_leads = ctx.serial_skip_leads
    mid_sticky_force_rot_n = ctx.mid_sticky_force_rot_n
    wait_pri = ctx.wait_pri
    unload_pads = ctx.unload_pads
    loaded = ctx.loaded
    queues = ctx.queues
    pickups = ctx.pickups
    dropoffs = ctx.dropoffs
    approach_station = ctx.approach_station
    done_seen = ctx.done_seen
    last_unload_pad = ctx.last_unload_pad
    free = ctx.free
    use_rrsc = ctx.use_rrsc
    use_rules = ctx.use_rules
    use_glocal = ctx.use_glocal
    rule_sys = ctx.rule_sys
    stage_sel = ctx.stage_sel
    blocked_streak = ctx.blocked_streak
    last_yielders = ctx.last_yielders
    _stall_serial_th = ctx._stall_serial_th
    steps = ctx.steps
    progress = ctx.progress
    sticky_winners = ctx.sticky_winners
    livelock_det = ctx.livelock_det
    livelock_mode = ctx.livelock_mode
    geom_handoff_until = ctx.geom_handoff_until
    unlock_no_prog = ctx.unlock_no_prog
    last_unlock_done = ctx.last_unlock_done
    unlock_rel0_streak = ctx.unlock_rel0_streak
    last_stall_drop_t = ctx.last_stall_drop_t
    stream_on = ctx.stream_on
    stall = ctx.stall
    claim_freeze_until = ctx.claim_freeze_until
    serial_endgame_ban_until = ctx.serial_endgame_ban_until
    _spath = ctx._spath
    _field = ctx._field
    _last_cell = ctx._last_cell
    _last_pitch = ctx._last_pitch
    _queue_pending = ctx._queue_pending
    extreme_pack = ctx.extreme_pack
    use_ecbs = ctx.use_ecbs
    def _pack_to_ctx():
        ctx.blocked = blocked
        ctx.move_blocked = move_blocked
        ctx.dist_cache = dist_cache
        ctx.base_fleet_busy = base_fleet_busy
        ctx.max_fleet_busy = max_fleet_busy
        ctx._pre_serial_fleet = _pre_serial_fleet
        ctx.serial_mode = serial_mode
        ctx.serial_lead = serial_lead
        ctx.serial_retreat_ttl = serial_retreat_ttl
        ctx.serial_stuck_ticks = serial_stuck_ticks
        ctx.serial_last_cell = serial_last_cell
        ctx.serial_ticks_since_unload = serial_ticks_since_unload
        ctx.serial_rotate_cool_until = serial_rotate_cool_until
        ctx.serial_reenter_cool_until = serial_reenter_cool_until
        ctx.serial_drain_from = serial_drain_from
        ctx.last_task_hold_t0 = last_task_hold_t0
        ctx.last_task_hold_best_manh = last_task_hold_best_manh
        ctx.now = now
        ctx.done = done
        ctx.total = total
        ctx.facn = facn
        ctx._pack_k_cap = _pack_k_cap
        ctx.mid_pack_futile_n = mid_pack_futile_n
        ctx.mid_pack_done_at_off = mid_pack_done_at_off
        ctx.mid_serial_ban_until = mid_serial_ban_until
        ctx.mid_pack_fuse_hits = mid_pack_fuse_hits
        ctx.mid_serial_sticky_done = mid_serial_sticky_done
        ctx.mid_sticky_upgrade_n = mid_sticky_upgrade_n
        ctx.serial_skip_apply = serial_skip_apply
        ctx.swap_retreat_n = swap_retreat_n
        ctx.path0_block_who = path0_block_who
        ctx.path0_block_ticks = path0_block_ticks
        ctx.is_synth = is_synth
        ctx.dense_maze = dense_maze
        ctx.serial_pack = serial_pack
        ctx.unlock_gated = unlock_gated
        ctx.lifelong_random = lifelong_random
        ctx.n_blocked_interior = n_blocked_interior
        ctx.names = names
        ctx.pose = pose
        ctx.carrying = carrying
        ctx.assigned = assigned
        ctx.home = home
        ctx.escape_goal = escape_goal
        ctx.escape_ttl = escape_ttl
        ctx.force_stay = force_stay
        ctx.face_commit = face_commit
        ctx.serial_skip_leads = serial_skip_leads
        ctx.mid_sticky_force_rot_n = mid_sticky_force_rot_n
        ctx.wait_pri = wait_pri
        ctx.unload_pads = unload_pads
        ctx.loaded = loaded
        ctx.queues = queues
        ctx.pickups = pickups
        ctx.dropoffs = dropoffs
        ctx.approach_station = approach_station
        ctx.done_seen = done_seen
        ctx.last_unload_pad = last_unload_pad
        ctx.free = free
        ctx.use_rrsc = use_rrsc
        ctx.use_rules = use_rules
        ctx.use_glocal = use_glocal
        ctx.rule_sys = rule_sys
        ctx.stage_sel = stage_sel
        ctx.blocked_streak = blocked_streak
        ctx.last_yielders = last_yielders
        ctx._stall_serial_th = _stall_serial_th
        ctx.steps = steps
        ctx.progress = progress
        ctx.sticky_winners = sticky_winners
        ctx.livelock_det = livelock_det
        ctx.livelock_mode = livelock_mode
        ctx.geom_handoff_until = geom_handoff_until
        ctx.unlock_no_prog = unlock_no_prog
        ctx.last_unlock_done = last_unlock_done
        ctx.unlock_rel0_streak = unlock_rel0_streak
        ctx.last_stall_drop_t = last_stall_drop_t
        ctx.stream_on = stream_on
        ctx.stall = stall
        ctx.claim_freeze_until = claim_freeze_until
        ctx.serial_endgame_ban_until = serial_endgame_ban_until
        ctx._spath = _spath
        ctx._field = _field
        ctx._last_cell = _last_cell
        ctx._last_pitch = _last_pitch
        ctx._queue_pending = _queue_pending
        ctx.extreme_pack = extreme_pack
        ctx.use_ecbs = use_ecbs
    def _unpack_from_ctx():
        nonlocal blocked, move_blocked, dist_cache, base_fleet_busy, max_fleet_busy, _pre_serial_fleet, serial_mode, serial_lead, serial_retreat_ttl, serial_stuck_ticks, serial_last_cell, serial_ticks_since_unload, serial_rotate_cool_until, serial_reenter_cool_until, serial_drain_from, last_task_hold_t0, last_task_hold_best_manh, now, done, total, facn, _pack_k_cap, mid_pack_futile_n, mid_pack_done_at_off, mid_serial_ban_until, mid_pack_fuse_hits, mid_serial_sticky_done, mid_sticky_upgrade_n, serial_skip_apply, swap_retreat_n, path0_block_who, path0_block_ticks, is_synth, dense_maze, serial_pack, unlock_gated, lifelong_random, n_blocked_interior, names, pose, carrying, assigned, home, escape_goal, escape_ttl, force_stay, face_commit, serial_skip_leads, mid_sticky_force_rot_n, wait_pri, unload_pads, loaded, queues, pickups, dropoffs, approach_station, done_seen, last_unload_pad, free, use_rrsc, use_rules, use_glocal, rule_sys, stage_sel, blocked_streak, last_yielders, _stall_serial_th, steps, progress, sticky_winners, livelock_det, livelock_mode, geom_handoff_until, unlock_no_prog, last_unlock_done, unlock_rel0_streak, last_stall_drop_t, stream_on, stall, claim_freeze_until, serial_endgame_ban_until, _spath, _field, _last_cell, _last_pitch, _queue_pending, extreme_pack, use_ecbs
        blocked = ctx.blocked
        move_blocked = ctx.move_blocked
        dist_cache = ctx.dist_cache
        base_fleet_busy = ctx.base_fleet_busy
        max_fleet_busy = ctx.max_fleet_busy
        _pre_serial_fleet = ctx._pre_serial_fleet
        serial_mode = ctx.serial_mode
        serial_lead = ctx.serial_lead
        serial_retreat_ttl = ctx.serial_retreat_ttl
        serial_stuck_ticks = ctx.serial_stuck_ticks
        serial_last_cell = ctx.serial_last_cell
        serial_ticks_since_unload = ctx.serial_ticks_since_unload
        serial_rotate_cool_until = ctx.serial_rotate_cool_until
        serial_reenter_cool_until = ctx.serial_reenter_cool_until
        serial_drain_from = ctx.serial_drain_from
        last_task_hold_t0 = ctx.last_task_hold_t0
        last_task_hold_best_manh = ctx.last_task_hold_best_manh
        now = ctx.now
        done = ctx.done
        total = ctx.total
        facn = ctx.facn
        _pack_k_cap = ctx._pack_k_cap
        mid_pack_futile_n = ctx.mid_pack_futile_n
        mid_pack_done_at_off = ctx.mid_pack_done_at_off
        mid_serial_ban_until = ctx.mid_serial_ban_until
        mid_pack_fuse_hits = ctx.mid_pack_fuse_hits
        mid_serial_sticky_done = ctx.mid_serial_sticky_done
        mid_sticky_upgrade_n = ctx.mid_sticky_upgrade_n
        serial_skip_apply = ctx.serial_skip_apply
        swap_retreat_n = ctx.swap_retreat_n
        path0_block_who = ctx.path0_block_who
        path0_block_ticks = ctx.path0_block_ticks
        is_synth = ctx.is_synth
        dense_maze = ctx.dense_maze
        serial_pack = ctx.serial_pack
        unlock_gated = ctx.unlock_gated
        lifelong_random = ctx.lifelong_random
        n_blocked_interior = ctx.n_blocked_interior
        names = ctx.names
        pose = ctx.pose
        carrying = ctx.carrying
        assigned = ctx.assigned
        home = ctx.home
        escape_goal = ctx.escape_goal
        escape_ttl = ctx.escape_ttl
        force_stay = ctx.force_stay
        face_commit = ctx.face_commit
        serial_skip_leads = ctx.serial_skip_leads
        mid_sticky_force_rot_n = ctx.mid_sticky_force_rot_n
        wait_pri = ctx.wait_pri
        unload_pads = ctx.unload_pads
        loaded = ctx.loaded
        queues = ctx.queues
        pickups = ctx.pickups
        dropoffs = ctx.dropoffs
        approach_station = ctx.approach_station
        done_seen = ctx.done_seen
        last_unload_pad = ctx.last_unload_pad
        free = ctx.free
        use_rrsc = ctx.use_rrsc
        use_rules = ctx.use_rules
        use_glocal = ctx.use_glocal
        rule_sys = ctx.rule_sys
        stage_sel = ctx.stage_sel
        blocked_streak = ctx.blocked_streak
        last_yielders = ctx.last_yielders
        _stall_serial_th = ctx._stall_serial_th
        steps = ctx.steps
        progress = ctx.progress
        sticky_winners = ctx.sticky_winners
        livelock_det = ctx.livelock_det
        livelock_mode = ctx.livelock_mode
        geom_handoff_until = ctx.geom_handoff_until
        unlock_no_prog = ctx.unlock_no_prog
        last_unlock_done = ctx.last_unlock_done
        unlock_rel0_streak = ctx.unlock_rel0_streak
        last_stall_drop_t = ctx.last_stall_drop_t
        stream_on = ctx.stream_on
        stall = ctx.stall
        claim_freeze_until = ctx.claim_freeze_until
        serial_endgame_ban_until = ctx.serial_endgame_ban_until
        _spath = ctx._spath
        _field = ctx._field
        _last_cell = ctx._last_cell
        _last_pitch = ctx._last_pitch
        _queue_pending = ctx._queue_pending
        extreme_pack = ctx.extreme_pack
        use_ecbs = ctx.use_ecbs
    def _enter_serial_fleet(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.enter_serial_fleet(*_a, **_k)
        _unpack_from_ctx()
        return _r
    def _serial_reenter_blocked(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.serial_reenter_blocked(*_a, **_k)
        _unpack_from_ctx()
        return _r
    def _mid_serial_enter_blocked(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.mid_serial_enter_blocked(*_a, **_k)
        _unpack_from_ctx()
        return _r
    def _evacuate_blockers(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.evacuate_blockers(*_a, **_k)
        _unpack_from_ctx()
        return _r
    def _goals_and_priority(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.goals_and_priority(*_a, **_k)
        _unpack_from_ctx()
        return _r
    def _release_approachers(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.release_approachers(*_a, **_k)
        _unpack_from_ctx()
        return _r
    try:
        # --- AI livelock detect (pose-freeze, ~40 ticks) + path-guided unblock ---
        _ll_feat = livelock_det.observe(
            t=int(now),
            poses=pose,
            carrying=set(carrying),
            assigned=set(assigned),
            pending=int(_queue_pending()),
            stall=int(stall),
        )
        _ai_detect = (
            livelock_mode in ("full", "detect")
            and livelock_det.should_unlock(t=int(now), feat=_ll_feat)
        )

        # Soft corridor unlock (stall clock) — used by off/plan, or as detect fallback.
        # SH17-class: much higher threshold + short freeze so unlock does not thrash.
        _rem = int(total) - int(done)
        _geom_handoff = bool(unlock_gated) and int(now) < int(geom_handoff_until)
        if unlock_gated:
            # Endgame: unlock more often — each soft cycle only frees ~1 task.
            # A3: during geometry handoff, raise soft threshold so Q6/path0 own the tick.
            if _geom_handoff:
                _soft_th, _soft_cd = 900, 1200
            elif _rem <= 10:
                _soft_th, _soft_cd = 220, 280
            elif _rem <= 25:
                _soft_th, _soft_cd = 320, 400
            else:
                _soft_th, _soft_cd = 550, 800
        else:
            _soft_th = 300
            _soft_cd = 250
        _want_soft = (
            (not _ai_detect)
            and (not _geom_handoff)
            and (use_rrsc or use_rules or lifelong_random)
            and bool(carrying)
            and int(stall) >= int(_soft_th)
            and (
                bool(assigned)
                or int(stall) >= (int(_soft_th) + 150)
                or _rem <= 8
            )
        )
        _do_unlock = (_ai_detect or _want_soft) and (
            now - int(last_stall_drop_t)
        ) >= (60 if _ai_detect else int(_soft_cd))
        if _do_unlock:
            use_plan = (not unlock_gated) and livelock_mode in ("full", "plan") and (
                _ai_detect or livelock_mode == "plan"
            )
            tag = (
                "livelock-AI"
                if (_ai_detect and livelock_mode == "full")
                else (
                    "livelock-detect"
                    if (_ai_detect and livelock_mode == "detect")
                    else (
                        "livelock-plan"
                        if (use_plan and livelock_mode == "plan")
                        else "corridor-unlock soft"
                    )
                )
            )
            if int(done) == int(last_unlock_done):
                unlock_no_prog += 1
            else:
                unlock_no_prog = 0
            last_unlock_done = int(done)
            if use_plan:
                _pre_goals = _goals_and_priority()
                plan = plan_unblock(
                    names=names,
                    poses=pose,
                    goals=_pre_goals,
                    carrying=set(carrying),
                    assigned=set(assigned),
                    blocked=blocked,
                    free=free,
                    escape_ttl=64,
                )
                n_rel = 0
                for agv in list(plan.release):
                    if agv not in assigned:
                        continue
                    task = assigned.pop(agv)
                    st = str(task.get("start_point") or "")
                    if approach_station.get(st) == agv:
                        approach_station.pop(st, None)
                    wait_pri[agv] = 0.0
                    face_commit.pop(agv, None)
                    n_rel += 1
                if _ll_feat.carrier_blocked >= 0.5 and assigned:
                    n_rel += _release_approachers()
                n_esc = 0
                for agv, dest_c in plan.escape.items():
                    if agv in carrying or agv in force_stay:
                        continue
                    escape_goal[agv] = dest_c
                    escape_ttl[agv] = 64
                    face_commit.pop(agv, None)
                    n_esc += 1
                for agv in plan.boost_carriers:
                    wait_pri[agv] = float(wait_pri.get(agv, 0.0)) + 500.0
                n_crit = len(plan.critical_cells)
            else:
                n_rel = _release_approachers()
                n_esc = _evacuate_blockers(ttl=72 if unlock_gated else 56)
                n_crit = 0
                # SH17 soft path: also path-guided escapes (evacuate alone is thin).
                if unlock_gated:
                    _pre_goals = _goals_and_priority()
                    plan = plan_unblock(
                        names=names,
                        poses=pose,
                        goals=_pre_goals,
                        carrying=set(carrying),
                        assigned=set(assigned),
                        blocked=blocked,
                        free=free,
                        escape_ttl=72,
                    )
                    for agv, dest_c in plan.escape.items():
                        if agv in carrying or agv in force_stay:
                            continue
                        if agv in escape_goal:
                            continue
                        escape_goal[agv] = dest_c
                        escape_ttl[agv] = 72
                        face_commit.pop(agv, None)
                        n_esc += 1
                    for agv in plan.boost_carriers:
                        wait_pri[agv] = float(wait_pri.get(agv, 0.0)) + 800.0
                    n_crit = len(plan.critical_cells)
            face_commit.clear()
            sticky_winners.clear()
            last_stall_drop_t = int(now)
            # A3: track soft unlock released=0; hand to serial geometry.
            _soft_tag = "corridor-unlock" in tag
            if unlock_gated and _soft_tag:
                if int(n_rel) == 0:
                    unlock_rel0_streak += 1
                else:
                    unlock_rel0_streak = 0
            # SH17-class: avoid long claim_freeze (starves recovery).
            # A3: after released=0 streak, freeze=0 so Q6/path0 can act.
            if unlock_gated and unlock_rel0_streak >= 3:
                claim_freeze_until = int(now)
                # Late rem: keep geometry in charge longer (SH17 98→100).
                _hand_ttl = 4000 if int(_rem) <= 5 else 1200
                geom_handoff_until = int(now) + int(_hand_ttl)
                print(
                    f"[greed_coop] geom-handoff t={now} "
                    f"rel0_streak={unlock_rel0_streak} "
                    f"until={geom_handoff_until} done={done}/{total}",
                    flush=True,
                )
                unlock_rel0_streak = 0
            else:
                claim_freeze_until = int(now) + (
                    8 if unlock_gated else (70 if use_plan else 80)
                )
            if _ai_detect:
                livelock_det.mark_fired(int(now))
            if lifelong_random and (_ai_detect or int(stall) >= 400):
                stream_on = True
            print(
                f"[greed_coop] {tag} t={now} stall={stall} "
                f"score={_ll_feat.score:.2f} freeze={_ll_feat.freeze_frac:.2f} "
                f"cblock={_ll_feat.carrier_blocked:.2f} "
                f"done={done}/{total} released={n_rel} escape={n_esc} "
                f"crit={n_crit} noprog={unlock_no_prog} "
                f"freeze->{claim_freeze_until}",
                flush=True,
            )
            # Deep SH17 stall: clear lock so contested gate can re-pick holder.
            if unlock_gated:
                progress.lock_holder = None
                progress.lock_pad = None
                progress.lock_ttl = 0
                stall = 0
                livelock_det.reset()
            # Serial completion: packed-map unlock, OR any-map long stall (P1).
            # Also enter when only an approacher is stuck (carry=0).
            # A3: geom handoff forces serial so Q6/mid-throat can run.
            _serial_want = (
                not serial_mode
                and not _serial_reenter_blocked()
                and not _mid_serial_enter_blocked()
                and (bool(carrying) or bool(assigned))
                and (
                    int(now) < int(geom_handoff_until)
                    or int(stall) >= int(_stall_serial_th)
                    or (
                        (serial_pack or dense_maze)
                        and (
                            (unlock_no_prog >= 3 and int(done) >= 1)
                            or unlock_no_prog >= 5
                        )
                    )
                )
            )
            if _serial_want and bool(getattr(ctx, "use_serial", True)):
                serial_mode = True
                _enter_serial_fleet()
                claim_freeze_until = int(now)
                if carrying:
                    n_rel += _release_approachers()

                    def _lead_key(n: str):
                        cell = pose[n][:2]
                        task = carrying.get(n) or {}
                        pads = unload_pads(str(task.get("destination") or ""))
                        if not pads:
                            return (1, 99, n)
                        best_reach = 999
                        best_manh = 99
                        for p in pads:
                            best_manh = min(best_manh, _manh(cell, p))
                            if cell == p:
                                best_reach = 0
                                continue
                            pl = _bfs_path_cells(cell, p, move_blocked)
                            if pl:
                                best_reach = min(best_reach, len(pl))
                        if best_reach < 999:
                            return (0, best_reach, n)
                        return (1, best_manh, n)

                    _pool = [
                        n for n in carrying if n not in serial_skip_leads
                    ] or list(carrying)
                    lead = min(_pool, key=_lead_key)
                    serial_lead = lead
                    wait_pri[lead] = float(wait_pri.get(lead, 0.0)) + 2000.0
                    escape_goal.pop(lead, None)
                    escape_ttl.pop(lead, None)
                    _ltask = carrying.get(lead) or {}
                    _lpads = unload_pads(str(_ltask.get("destination") or ""))
                    lead_path: Set[Cell] = set()
                    if _lpads and lead in pose:
                        lead_path = set(
                            _bfs_path_cells(
                                pose[lead][:2], _lpads[0], move_blocked
                            )[:16]
                        )
                        lead_path.add(pose[lead][:2])
                        lead_path.update(_lpads)
                    for agv in names:
                        if agv == lead or agv in force_stay:
                            continue
                        if agv in assigned:
                            task = assigned.pop(agv)
                            st = str(task.get("start_point") or "")
                            if approach_station.get(st) == agv:
                                approach_station.pop(st, None)
                        park_c = home.get(agv)
                        if park_c is not None and park_c not in lead_path:
                            escape_goal[agv] = park_c
                            escape_ttl[agv] = 220
                        face_commit.pop(agv, None)
                    progress.lock_holder = lead
                    progress.lock_pad = _lpads[0] if _lpads else None
                    progress.lock_ttl = 240
                    print(
                        f"[greed_coop] serial-mode ON t={now} lead={lead} "
                        f"done={done}/{total} carry={len(carrying)} "
                        f"path={len(lead_path)}",
                        flush=True,
                    )
                else:
                    serial_lead = None
                    print(
                        f"[greed_coop] serial-mode ON t={now} lead=None "
                        f"done={done}/{total} approach={len(assigned)}",
                        flush=True,
                    )

        # Enter serial even when unlock cannot fire (carry=0, approacher stuck).
        # P1: no dense/serial_pack gate — long stall alone is enough.
        if (
            bool(getattr(ctx, "use_serial", True))
            and not serial_mode
            and not _serial_reenter_blocked()
            and not _mid_serial_enter_blocked()
            and int(stall) >= int(_stall_serial_th)
            and (bool(carrying) or bool(assigned))
        ):
            serial_mode = True
            _enter_serial_fleet()
            claim_freeze_until = int(now)
            serial_lead = None
            print(
                f"[greed_coop] serial-mode ON (stall) t={now} "
                f"done={done}/{total} carry={len(carrying)} "
                f"approach={len(assigned)}",
                flush=True,
            )

    finally:
        if not bool(getattr(ctx, "use_serial", True)):
            serial_mode = False
            serial_lead = None
        ctx.serial_mode = serial_mode
        ctx.serial_lead = serial_lead
        ctx.claim_freeze_until = claim_freeze_until
        ctx.geom_handoff_until = geom_handoff_until
        ctx.unlock_no_prog = unlock_no_prog
        ctx.last_unlock_done = last_unlock_done
        ctx.unlock_rel0_streak = unlock_rel0_streak
        ctx.last_stall_drop_t = last_stall_drop_t
        ctx.stream_on = stream_on
        ctx.stall = stall
        ctx.base_fleet_busy = base_fleet_busy
        ctx.max_fleet_busy = max_fleet_busy
        ctx._pre_serial_fleet = _pre_serial_fleet
        ctx.blocked = blocked
        ctx.serial_retreat_ttl = serial_retreat_ttl
        ctx.serial_stuck_ticks = serial_stuck_ticks
        ctx.serial_last_cell = serial_last_cell
        ctx.serial_ticks_since_unload = serial_ticks_since_unload
        ctx.serial_rotate_cool_until = serial_rotate_cool_until
        ctx.serial_reenter_cool_until = serial_reenter_cool_until
