"""Serial-fleet geometry and single-file desired motion."""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Set, Tuple

from greed_coop_mcts.grid_util import (
    Cell,
    env_flag_on as _env_flag_on,
    pickup_approach as _pickup_approach,
    neighbors4 as _neighbors4,
    manh as _manh,
    bfs_path_cells as _bfs_path_cells,
)

def force_nav_walls_only(ctx):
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
    try:
        """Keep station no-step; only refresh if soft nav drifted."""
        if blocked == move_blocked:
            return
        blocked = set(move_blocked)
        dist_cache.clear()
    finally:
        ctx.blocked = blocked

def enter_serial_fleet(ctx):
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
    def _unpack_from_ctx():
        nonlocal blocked, move_blocked, dist_cache, base_fleet_busy, max_fleet_busy, _pre_serial_fleet, serial_mode, serial_lead, serial_retreat_ttl, serial_stuck_ticks, serial_last_cell, serial_ticks_since_unload, serial_rotate_cool_until, serial_reenter_cool_until, serial_drain_from, last_task_hold_t0, last_task_hold_best_manh, now, done, total, facn, _pack_k_cap, mid_pack_futile_n, mid_pack_done_at_off, mid_serial_ban_until, mid_pack_fuse_hits, mid_serial_sticky_done, mid_sticky_upgrade_n, serial_skip_apply, swap_retreat_n, path0_block_who, path0_block_ticks, is_synth, dense_maze, serial_pack, unlock_gated, lifelong_random, n_blocked_interior, names, pose, carrying, assigned, home, escape_goal, escape_ttl, force_stay, face_commit, serial_skip_leads, mid_sticky_force_rot_n, wait_pri, unload_pads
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
    def _force_nav_walls_only(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.force_nav_walls_only(*_a, **_k)
        _unpack_from_ctx()
        return _r
    try:
        _pre_serial_fleet = max(int(base_fleet_busy), int(_pre_serial_fleet), 1)
        base_fleet_busy = 1
        max_fleet_busy = 1
        _force_nav_walls_only()
    finally:
        ctx.base_fleet_busy = base_fleet_busy
        ctx.max_fleet_busy = max_fleet_busy
        ctx._pre_serial_fleet = _pre_serial_fleet
        ctx.blocked = blocked

def exit_serial_fleet(ctx, *, cool: int = 300):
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
    try:
        if not serial_mode:
            return
        serial_mode = False
        serial_lead = None
        serial_retreat_ttl = 0
        serial_stuck_ticks = 0
        serial_last_cell = None
        serial_ticks_since_unload = 0
        serial_rotate_cool_until = 0
        serial_drain_from.clear()
        last_task_hold_t0 = 0
        last_task_hold_best_manh = 99
        if int(cool) > 0 and int(done) < int(total):
            serial_reenter_cool_until = int(now) + int(cool)
        restored = int(_pre_serial_fleet) if _pre_serial_fleet else 3
        if facn is not None:
            try:
                restored = int(
                    facn.current_k(remaining=max(0, int(total) - int(done)))
                )
            except Exception:  # noqa: BLE001
                pass
        if _pack_k_cap is not None:
            restored = min(int(restored), int(_pack_k_cap))
        restored = max(1, int(restored))
        base_fleet_busy = restored
        max_fleet_busy = max(int(max_fleet_busy), restored)
    finally:
        ctx.serial_mode = serial_mode
        ctx.serial_lead = serial_lead
        ctx.base_fleet_busy = base_fleet_busy
        ctx.max_fleet_busy = max_fleet_busy
        ctx.serial_retreat_ttl = serial_retreat_ttl
        ctx.serial_stuck_ticks = serial_stuck_ticks
        ctx.serial_last_cell = serial_last_cell
        ctx.serial_ticks_since_unload = serial_ticks_since_unload
        ctx.serial_rotate_cool_until = serial_rotate_cool_until
        ctx.serial_reenter_cool_until = serial_reenter_cool_until
        ctx.last_task_hold_t0 = last_task_hold_t0
        ctx.last_task_hold_best_manh = last_task_hold_best_manh

def serial_reenter_blocked(ctx):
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
    return int(now) < int(serial_reenter_cool_until)

def mid_serial_enter_blocked(ctx):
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
    # Sticky extends ban length only. Blocking re-enter until done↑ made
    # 16620/19790 permanently leave serial after sticky (no force-rotate).
    return int(now) < int(mid_serial_ban_until)

def apply_mid_pack_off(ctx, *, tag: str):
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
    def _unpack_from_ctx():
        nonlocal blocked, move_blocked, dist_cache, base_fleet_busy, max_fleet_busy, _pre_serial_fleet, serial_mode, serial_lead, serial_retreat_ttl, serial_stuck_ticks, serial_last_cell, serial_ticks_since_unload, serial_rotate_cool_until, serial_reenter_cool_until, serial_drain_from, last_task_hold_t0, last_task_hold_best_manh, now, done, total, facn, _pack_k_cap, mid_pack_futile_n, mid_pack_done_at_off, mid_serial_ban_until, mid_pack_fuse_hits, mid_serial_sticky_done, mid_sticky_upgrade_n, serial_skip_apply, swap_retreat_n, path0_block_who, path0_block_ticks, is_synth, dense_maze, serial_pack, unlock_gated, lifelong_random, n_blocked_interior, names, pose, carrying, assigned, home, escape_goal, escape_ttl, force_stay, face_commit, serial_skip_leads, mid_sticky_force_rot_n, wait_pri, unload_pads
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
    def _exit_serial_fleet(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.exit_serial_fleet(*_a, **_k)
        _unpack_from_ctx()
        return _r
    def _evacuate_blockers(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.evacuate_blockers(*_a, **_k)
        _unpack_from_ctx()
        return _r
    try:
        """Exit mid serial; fuse after repeated futile OFF at same done."""
        rem = max(0, int(total) - int(done))
        pack = int(n_blocked_interior)
        cool = 400
        # v12: early hard maps (18812 pack≈131) need fuse below old 140 cut.
        _fuse_pack = (
            130
            if (
                bool(is_synth)
                and bool(dense_maze)
                and int(done) < 70
            )
            else 140
        )
        if (
            bool(is_synth)
            and (bool(dense_maze) or bool(serial_pack))
            and pack >= int(_fuse_pack)
            and rem > 8
            and _env_flag_on("GREED_MID_PACK_FUSE", True)
        ):
            if int(done) == int(mid_pack_done_at_off):
                mid_pack_futile_n += 1
            else:
                # P1: micro-progress Δdone≤3 keeps fuse hits (19951 creep).
                _dd = (
                    abs(int(done) - int(mid_pack_done_at_off))
                    if int(mid_pack_done_at_off) >= 0
                    else 99
                )
                mid_pack_futile_n = 1
                mid_pack_done_at_off = int(done)
                if _dd > 3:
                    mid_pack_fuse_hits = 0
            if mid_pack_futile_n >= 3:
                mid_pack_fuse_hits += 1
                ban = 1600
                cool = 1600
                sticky = 0
                lead_dest = ""
                if serial_lead is not None:
                    lead_dest = str(
                        (carrying.get(serial_lead) or {}).get("destination")
                        or ""
                    )
                n_same = 0
                if lead_dest:
                    n_same = sum(
                        1
                        for _a, t in carrying.items()
                        if str(t.get("destination") or "") == lead_dest
                    )
                # Sticky until done↑ (gated). Bands:
                # - deep/late: n_same≥2 (19439/16620)
                # - corridor: no n_same (19790) pack≥150 hits≥2 rem∈(12,30]
                # - early-pack (v12 P0): done<40 rem>30 pack≥130 (16491/19347)
                # - unlock seam: unlock_gated pack≥140 hits≥2 n_same≥1
                _sticky_ok = False
                _sticky_ban = 5000
                if _env_flag_on("GREED_MID_PACK_STICKY_BAN", True):
                    if n_same >= 2 and (
                        (
                            mid_pack_fuse_hits >= 2
                            and pack >= 165
                            and rem > 20
                        )
                        or (
                            mid_pack_fuse_hits >= 2
                            and pack >= 160
                            and 12 < rem <= 20
                        )
                    ):
                        _sticky_ok = True
                        _sticky_ban = 5000
                    elif (
                        mid_pack_fuse_hits >= 2
                        and pack >= 150
                        and 12 < rem <= 30
                        and _env_flag_on(
                            "GREED_MID_CORRIDOR_STICKY_NO_NSAME", True
                        )
                    ):
                        _sticky_ok = True
                        _sticky_ban = 4000
                    elif (
                        bool(is_synth)
                        and bool(dense_maze)
                        and mid_pack_fuse_hits >= 2
                        and pack >= 130
                        and rem > 20
                        and int(done) < 70
                        and _env_flag_on("GREED_EARLY_PACK_STICKY", True)
                    ):
                        _sticky_ok = True
                        # Shorter ban → more serial time for swap-retreat/rotate.
                        _sticky_ban = 2500
                    elif (
                        bool(unlock_gated)
                        and mid_pack_fuse_hits >= 2
                        and pack >= 140
                        and rem > 20
                        and n_same >= 1
                        and _env_flag_on("GREED_UNLOCK_PACK_STICKY", True)
                    ):
                        _sticky_ok = True
                        _sticky_ban = 3000
                if _sticky_ok:
                    # P1 upgrade: same-done re-sticky → column clear.
                    # Q7: decay ban with up so serial is not starved (16491).
                    if (
                        int(mid_serial_sticky_done) == int(done)
                        and _env_flag_on("GREED_STICKY_UPGRADE", True)
                    ):
                        mid_sticky_upgrade_n += 1
                        if _env_flag_on("GREED_STICKY_BAN_DECAY", True):
                            _sticky_ban = max(
                                1200,
                                2500 - 400 * int(mid_sticky_upgrade_n),
                            )
                        else:
                            _sticky_ban = max(int(_sticky_ban), 5000)
                    ban = int(_sticky_ban)
                    cool = int(_sticky_ban)
                    mid_serial_sticky_done = int(done)
                    sticky = 1
                    swap_retreat_n = 0
                    path0_block_who = None
                    path0_block_ticks = 0
                mid_serial_ban_until = int(now) + int(ban)
                for agv in names:
                    if agv == serial_lead:
                        continue
                    if agv not in carrying and agv not in assigned:
                        continue
                    park_c = home.get(agv)
                    if park_c is None:
                        continue
                    escape_goal[agv] = park_c
                    escape_ttl[agv] = max(
                        int(escape_ttl.get(agv, 0)),
                        800 if sticky and mid_sticky_upgrade_n else 300,
                    )
                    force_stay.discard(agv)
                    face_commit.pop(agv, None)
                # Sticky → force-clear lead path[:3] (+ column on upgrade).
                if sticky and serial_lead is not None:
                    _lc = pose[serial_lead][:2]
                    _ld = str(
                        (carrying.get(serial_lead) or {}).get("destination")
                        or ""
                    )
                    _lp = unload_pads(_ld)
                    _occ = {pose[n][:2]: n for n in names}
                    _spath: list = []
                    if _lp:
                        _g = min(_lp, key=lambda c: (_manh(_lc, c), c))
                        _spath = list(
                            _bfs_path_cells(_lc, _g, move_blocked) or []
                        )
                    _clear_cells = set(_spath[:3])
                    if mid_sticky_upgrade_n > 0:
                        for n2, cell2 in _occ.items():
                            if n2 == serial_lead:
                                continue
                            if cell2[0] == _lc[0] or cell2 in _clear_cells:
                                _clear_cells.add(cell2)
                    for cell in _clear_cells:
                        who = _occ.get(cell)
                        if who is None or who == serial_lead:
                            continue
                        park_c = home.get(who)
                        if park_c is not None:
                            escape_goal[who] = park_c
                            escape_ttl[who] = max(
                                int(escape_ttl.get(who, 0)), 800
                            )
                        force_stay.discard(who)
                        face_commit.pop(who, None)
                    # Upgrade: skip current lead next re-enter (force rotate).
                    if mid_sticky_upgrade_n > 0 and serial_lead is not None:
                        serial_skip_leads.add(serial_lead)
                _evacuate_blockers(ttl=160 if not sticky else 200)
                print(
                    f"[greed_coop] mid-pack-fuse t={now} tag={tag} "
                    f"pack={pack} futile={mid_pack_futile_n} "
                    f"hits={mid_pack_fuse_hits} sticky={sticky} "
                    f"up={mid_sticky_upgrade_n} ban={ban} "
                    f"done={done}/{total}",
                    flush=True,
                )
                mid_pack_futile_n = 0
        _evacuate_blockers(ttl=120)
        print(
            f"[greed_coop] serial-mode OFF ({tag}) t={now} "
            f"pack={pack} since={serial_ticks_since_unload} "
            f"cool={cool} done={done}/{total}",
            flush=True,
        )
        _exit_serial_fleet(cool=int(cool))
        serial_skip_apply = True
    finally:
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
        ctx.serial_mode = serial_mode
        ctx.serial_lead = serial_lead
        ctx.base_fleet_busy = base_fleet_busy
        ctx.max_fleet_busy = max_fleet_busy
        ctx.serial_retreat_ttl = serial_retreat_ttl
        ctx.serial_stuck_ticks = serial_stuck_ticks
        ctx.serial_last_cell = serial_last_cell
        ctx.serial_ticks_since_unload = serial_ticks_since_unload
        ctx.serial_rotate_cool_until = serial_rotate_cool_until
        ctx.serial_reenter_cool_until = serial_reenter_cool_until
        ctx.last_task_hold_t0 = last_task_hold_t0
        ctx.last_task_hold_best_manh = last_task_hold_best_manh
        ctx.blocked = blocked
        ctx._pre_serial_fleet = _pre_serial_fleet

def lead_on_far_rim(ctx, lead_cell=None):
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
    cell = lead_cell
    if cell is None and serial_lead is not None and serial_lead in pose:
        cell = pose[serial_lead][:2]
    if cell is None:
        return False
    return (
        int(cell[0]) <= 1
        or int(cell[1]) <= 1
        or int(cell[0]) >= 20
        or int(cell[1]) >= 20
    )

def early_rim_pred(ctx, *, since: int, far_rim: bool = False, has_squatters: bool = False, require_rim: bool = False):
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
    def _unpack_from_ctx():
        nonlocal blocked, move_blocked, dist_cache, base_fleet_busy, max_fleet_busy, _pre_serial_fleet, serial_mode, serial_lead, serial_retreat_ttl, serial_stuck_ticks, serial_last_cell, serial_ticks_since_unload, serial_rotate_cool_until, serial_reenter_cool_until, serial_drain_from, last_task_hold_t0, last_task_hold_best_manh, now, done, total, facn, _pack_k_cap, mid_pack_futile_n, mid_pack_done_at_off, mid_serial_ban_until, mid_pack_fuse_hits, mid_serial_sticky_done, mid_sticky_upgrade_n, serial_skip_apply, swap_retreat_n, path0_block_who, path0_block_ticks, is_synth, dense_maze, serial_pack, unlock_gated, lifelong_random, n_blocked_interior, names, pose, carrying, assigned, home, escape_goal, escape_ttl, force_stay, face_commit, serial_skip_leads, mid_sticky_force_rot_n, wait_pri, unload_pads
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
    def _lead_on_far_rim(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.lead_on_far_rim(*_a, **_k)
        _unpack_from_ctx()
        return _r
    """Shared early-rim trigger (tube-squat + rim-watchdog)."""
    pack_n = int(n_blocked_interior)
    _rim = bool(far_rim) or _lead_on_far_rim()
    if require_rim and not (_rim or has_squatters):
        return False
    return (
        bool(is_synth)
        and bool(dense_maze)
        and _env_flag_on("GREED_EARLY_RIM_HOSTAGE", True)
        and int(done) < 40
        and 100 <= pack_n < 140
        and serial_ticks_since_unload >= int(since)
        and (_rim or has_squatters)
    )

def mid_pack_esc_pred(ctx, *, since_hi: int, since_lo: int, rem_min: int = 10, pack_hi: int = 120, pack_lo: int = 100):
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
    def _unpack_from_ctx():
        nonlocal blocked, move_blocked, dist_cache, base_fleet_busy, max_fleet_busy, _pre_serial_fleet, serial_mode, serial_lead, serial_retreat_ttl, serial_stuck_ticks, serial_last_cell, serial_ticks_since_unload, serial_rotate_cool_until, serial_reenter_cool_until, serial_drain_from, last_task_hold_t0, last_task_hold_best_manh, now, done, total, facn, _pack_k_cap, mid_pack_futile_n, mid_pack_done_at_off, mid_serial_ban_until, mid_pack_fuse_hits, mid_serial_sticky_done, mid_sticky_upgrade_n, serial_skip_apply, swap_retreat_n, path0_block_who, path0_block_ticks, is_synth, dense_maze, serial_pack, unlock_gated, lifelong_random, n_blocked_interior, names, pose, carrying, assigned, home, escape_goal, escape_ttl, force_stay, face_commit, serial_skip_leads, mid_sticky_force_rot_n, wait_pri, unload_pads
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
    def _mid_serial_throat_ok(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.mid_serial_throat_ok(*_a, **_k)
        _unpack_from_ctx()
        return _r
    """Shared mid-pack escalate (tube-squat + mid-pack-watchdog)."""
    rem = max(0, int(total) - int(done))
    pack_n = int(n_blocked_interior)
    return (
        _mid_serial_throat_ok()
        and _env_flag_on("GREED_MID_PACK_ESCALATE", True)
        and rem > int(rem_min)
        and (
            (
                pack_n >= int(pack_hi)
                and serial_ticks_since_unload >= int(since_hi)
            )
            or (
                pack_n >= int(pack_lo)
                and len(carrying) >= 3
                and serial_ticks_since_unload >= int(since_lo)
            )
        )
    )

def apply_early_rim_hostage(ctx, *, tag: str):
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
    def _unpack_from_ctx():
        nonlocal blocked, move_blocked, dist_cache, base_fleet_busy, max_fleet_busy, _pre_serial_fleet, serial_mode, serial_lead, serial_retreat_ttl, serial_stuck_ticks, serial_last_cell, serial_ticks_since_unload, serial_rotate_cool_until, serial_reenter_cool_until, serial_drain_from, last_task_hold_t0, last_task_hold_best_manh, now, done, total, facn, _pack_k_cap, mid_pack_futile_n, mid_pack_done_at_off, mid_serial_ban_until, mid_pack_fuse_hits, mid_serial_sticky_done, mid_sticky_upgrade_n, serial_skip_apply, swap_retreat_n, path0_block_who, path0_block_ticks, is_synth, dense_maze, serial_pack, unlock_gated, lifelong_random, n_blocked_interior, names, pose, carrying, assigned, home, escape_goal, escape_ttl, force_stay, face_commit, serial_skip_leads, mid_sticky_force_rot_n, wait_pri, unload_pads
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
    def _exit_serial_fleet(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.exit_serial_fleet(*_a, **_k)
        _unpack_from_ctx()
        return _r
    def _evacuate_blockers(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.evacuate_blockers(*_a, **_k)
        _unpack_from_ctx()
        return _r
    try:
        """P2: early low-pack rim/tube hostage (11605-class).

        Mid-pack fuse needs pack≥140; maps with pack∈[100,140) can spin
        serial lead forever on the far rim. Force evacuate + mid-ban +
        lead lockout without raising the global fuse floor.
        """
        ban = 2000
        mid_serial_ban_until = max(int(mid_serial_ban_until), int(now) + ban)
        serial_rotate_cool_until = max(
            int(serial_rotate_cool_until), int(now) + 400
        )
        for agv in names:
            if agv == serial_lead:
                continue
            if agv not in carrying and agv not in assigned:
                continue
            park_c = home.get(agv)
            if park_c is None:
                continue
            escape_goal[agv] = park_c
            escape_ttl[agv] = max(int(escape_ttl.get(agv, 0)), 300)
            force_stay.discard(agv)
            face_commit.pop(agv, None)
        _evacuate_blockers(ttl=160)
        print(
            f"[greed_coop] early-rim-hostage t={now} tag={tag} "
            f"pack={int(n_blocked_interior)} since={serial_ticks_since_unload} "
            f"ban={ban} lead={serial_lead} done={done}/{total}",
            flush=True,
        )
        serial_lead = None
        serial_ticks_since_unload = 0
        serial_stuck_ticks = 0
        serial_last_cell = None
        serial_retreat_ttl = 0
        serial_drain_from.clear()
        _exit_serial_fleet(cool=int(ban))
        serial_skip_apply = True
    finally:
        ctx.mid_serial_ban_until = mid_serial_ban_until
        ctx.serial_skip_apply = serial_skip_apply
        ctx.serial_lead = serial_lead
        ctx.serial_ticks_since_unload = serial_ticks_since_unload
        ctx.serial_stuck_ticks = serial_stuck_ticks
        ctx.serial_last_cell = serial_last_cell
        ctx.serial_retreat_ttl = serial_retreat_ttl
        ctx.serial_rotate_cool_until = serial_rotate_cool_until
        ctx.serial_mode = serial_mode
        ctx.base_fleet_busy = base_fleet_busy
        ctx.max_fleet_busy = max_fleet_busy
        ctx.serial_reenter_cool_until = serial_reenter_cool_until
        ctx.last_task_hold_t0 = last_task_hold_t0
        ctx.last_task_hold_best_manh = last_task_hold_best_manh
        ctx.blocked = blocked
        ctx._pre_serial_fleet = _pre_serial_fleet

def endgame_active(ctx):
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
    # Soft endgame: enter serial earlier (old VI massed at 80–89).
    rem = max(0, int(total) - int(done))
    return rem <= 10 or int(done) >= 90

def endgame_hold(ctx):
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
    # Hard hold: only the last couple tasks. Broader thresholds (rem<=5 /
    # done>=95) re-trapped 10079 in tube swaps after soft progress.
    rem = max(0, int(total) - int(done))
    return rem <= 2

def mid_serial_throat_ok(ctx):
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
    def _unpack_from_ctx():
        nonlocal blocked, move_blocked, dist_cache, base_fleet_busy, max_fleet_busy, _pre_serial_fleet, serial_mode, serial_lead, serial_retreat_ttl, serial_stuck_ticks, serial_last_cell, serial_ticks_since_unload, serial_rotate_cool_until, serial_reenter_cool_until, serial_drain_from, last_task_hold_t0, last_task_hold_best_manh, now, done, total, facn, _pack_k_cap, mid_pack_futile_n, mid_pack_done_at_off, mid_serial_ban_until, mid_pack_fuse_hits, mid_serial_sticky_done, mid_sticky_upgrade_n, serial_skip_apply, swap_retreat_n, path0_block_who, path0_block_ticks, is_synth, dense_maze, serial_pack, unlock_gated, lifelong_random, n_blocked_interior, names, pose, carrying, assigned, home, escape_goal, escape_ttl, force_stay, face_commit, serial_skip_leads, mid_sticky_force_rot_n, wait_pri, unload_pads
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
    def _endgame_active(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.endgame_active(*_a, **_k)
        _unpack_from_ctx()
        return _r
    """Mid-serial corridor fixes: SYN dense + unlock/dense SH (SH17)."""
    return (
        (
            bool(is_synth)
            or bool(unlock_gated)
            or bool(dense_maze)
        )
        and (bool(dense_maze) or bool(serial_pack))
        and bool(serial_mode)
        and serial_lead is not None
        and serial_lead in carrying
        and (not lifelong_random)
        and (not _endgame_active())
        and _env_flag_on("GREED_MID_THROAT", True)
    )

def sticky_lead_key(ctx, n: str):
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
    """Shared lead score for sticky force-rotate (ban-drain + in-serial)."""
    cell = pose[n][:2]
    pads = unload_pads(
        str((carrying.get(n) or {}).get("destination") or "")
    )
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

def sticky_force_rotate_pick(ctx, *, tag: str):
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
    def _unpack_from_ctx():
        nonlocal blocked, move_blocked, dist_cache, base_fleet_busy, max_fleet_busy, _pre_serial_fleet, serial_mode, serial_lead, serial_retreat_ttl, serial_stuck_ticks, serial_last_cell, serial_ticks_since_unload, serial_rotate_cool_until, serial_reenter_cool_until, serial_drain_from, last_task_hold_t0, last_task_hold_best_manh, now, done, total, facn, _pack_k_cap, mid_pack_futile_n, mid_pack_done_at_off, mid_serial_ban_until, mid_pack_fuse_hits, mid_serial_sticky_done, mid_sticky_upgrade_n, serial_skip_apply, swap_retreat_n, path0_block_who, path0_block_ticks, is_synth, dense_maze, serial_pack, unlock_gated, lifelong_random, n_blocked_interior, names, pose, carrying, assigned, home, escape_goal, escape_ttl, force_stay, face_commit, serial_skip_leads, mid_sticky_force_rot_n, wait_pri, unload_pads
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
    def _sticky_lead_key(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.sticky_lead_key(*_a, **_k)
        _unpack_from_ctx()
        return _r
    try:
        """Pick next sticky lead; updates skip/rot counters. None if exhausted."""
        if (
            len(carrying) <= 1
            or mid_sticky_force_rot_n >= 3
            or not _env_flag_on("GREED_STICKY_FORCE_ROTATE", True)
        ):
            return None
        _carr = [n for n in carrying if n not in serial_skip_leads] or list(
            carrying.keys()
        )
        if len(_carr) < 2 and serial_lead is None:
            _carr = list(carrying.keys())
        if len(_carr) < 1:
            return None
        if serial_mode and serial_lead is not None:
            _alts = [
                n
                for n in carrying
                if n != serial_lead and n not in serial_skip_leads
            ] or [n for n in carrying if n != serial_lead]
            if not _alts:
                return None
            old_lead = serial_lead
            serial_skip_leads.clear()
            serial_skip_leads.add(old_lead)
            new_lead = min(_alts, key=_sticky_lead_key)
        else:
            _fail = max(list(carrying.keys()), key=_sticky_lead_key)
            _alts = [n for n in carrying if n != _fail]
            if not _alts:
                return None
            old_lead = next(iter(serial_skip_leads), _fail)
            serial_skip_leads.clear()
            serial_skip_leads.add(_fail)
            new_lead = min(_alts, key=_sticky_lead_key)
        mid_sticky_force_rot_n += 1
        for n2 in list(carrying.keys()):
            if n2 == new_lead:
                continue
            park_c = home.get(n2)
            if park_c is None:
                continue
            escape_goal[n2] = park_c
            escape_ttl[n2] = max(int(escape_ttl.get(n2, 0)), 600)
            force_stay.discard(n2)
            face_commit.pop(n2, None)
        print(
            f"[greed_coop] sticky-force-rotate t={now} "
            f"old={old_lead} lead={new_lead} "
            f"n={mid_sticky_force_rot_n} {tag} "
            f"done={done}/{total}",
            flush=True,
        )
        if mid_sticky_force_rot_n >= 3:
            mid_sticky_upgrade_n += 1
            serial_skip_leads.clear()
            print(
                f"[greed_coop] sticky-rotate-exhaust t={now} "
                f"{tag} up={mid_sticky_upgrade_n} "
                f"done={done}/{total}",
                flush=True,
            )
        return new_lead
    finally:
        ctx.mid_sticky_force_rot_n = mid_sticky_force_rot_n
        ctx.mid_sticky_upgrade_n = mid_sticky_upgrade_n

def maybe_serial_desired(ctx):
    """Serial hard-step / single-file sliding. Returns desired or None."""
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
    use_rrsc = ctx.use_rrsc
    n_rrsc_ticks = ctx.n_rrsc_ticks
    stall = ctx.stall
    pickups = ctx.pickups
    blocked_streak = ctx.blocked_streak
    last_yielders = ctx.last_yielders
    mono_lane_evac_n = ctx.mono_lane_evac_n
    deadend_unpack_n = ctx.deadend_unpack_n
    last_task_fallback_n = ctx.last_task_fallback_n
    serial_endgame_ban_until = ctx.serial_endgame_ban_until
    progress = ctx.progress
    claim_freeze_until = ctx.claim_freeze_until
    goals = getattr(ctx, "goals", {}) or {}
    meet_pri = getattr(ctx, "meet_pri", {}) or {}
    true_goals = getattr(ctx, "true_goals", goals) or goals
    dropoffs = ctx.dropoffs
    geom_handoff_until = ctx.geom_handoff_until
    _bfs_next = ctx._bfs_next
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
        ctx.goals = goals
        ctx.meet_pri = meet_pri
        ctx.true_goals = true_goals
        ctx.geom_handoff_until = geom_handoff_until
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
        ctx.use_rrsc = use_rrsc
        ctx.n_rrsc_ticks = n_rrsc_ticks
        ctx.stall = stall
        ctx.pickups = pickups
        ctx.blocked_streak = blocked_streak
        ctx.last_yielders = last_yielders
        ctx.mono_lane_evac_n = mono_lane_evac_n
        ctx.deadend_unpack_n = deadend_unpack_n
        ctx.last_task_fallback_n = last_task_fallback_n
        ctx.serial_endgame_ban_until = serial_endgame_ban_until
        ctx.progress = progress
        ctx.claim_freeze_until = claim_freeze_until
    def _unpack_from_ctx():
        nonlocal blocked, move_blocked, dist_cache, base_fleet_busy, max_fleet_busy, _pre_serial_fleet, serial_mode, serial_lead, serial_retreat_ttl, serial_stuck_ticks, serial_last_cell, serial_ticks_since_unload, serial_rotate_cool_until, serial_reenter_cool_until, serial_drain_from, last_task_hold_t0, last_task_hold_best_manh, now, done, total, facn, _pack_k_cap, mid_pack_futile_n, mid_pack_done_at_off, mid_serial_ban_until, mid_pack_fuse_hits, mid_serial_sticky_done, mid_sticky_upgrade_n, serial_skip_apply, swap_retreat_n, path0_block_who, path0_block_ticks, is_synth, dense_maze, serial_pack, unlock_gated, lifelong_random, n_blocked_interior, names, pose, carrying, assigned, home, escape_goal, escape_ttl, force_stay, face_commit, serial_skip_leads, mid_sticky_force_rot_n, wait_pri, unload_pads, use_rrsc, n_rrsc_ticks, stall, pickups, blocked_streak, last_yielders, mono_lane_evac_n, deadend_unpack_n, last_task_fallback_n, serial_endgame_ban_until, progress, claim_freeze_until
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
        use_rrsc = ctx.use_rrsc
        n_rrsc_ticks = ctx.n_rrsc_ticks
        stall = ctx.stall
        pickups = ctx.pickups
        blocked_streak = ctx.blocked_streak
        last_yielders = ctx.last_yielders
        mono_lane_evac_n = ctx.mono_lane_evac_n
        deadend_unpack_n = ctx.deadend_unpack_n
        last_task_fallback_n = ctx.last_task_fallback_n
        serial_endgame_ban_until = ctx.serial_endgame_ban_until
        progress = ctx.progress
        claim_freeze_until = ctx.claim_freeze_until
        goals = ctx.goals
        meet_pri = ctx.meet_pri
        true_goals = ctx.true_goals
        dropoffs = ctx.dropoffs
        geom_handoff_until = ctx.geom_handoff_until
        _bfs_next = ctx._bfs_next
    def _exit_serial_fleet(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.exit_serial_fleet(*_a, **_k)
        _unpack_from_ctx()
        return _r
    def _apply_mid_pack_off(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.apply_mid_pack_off(*_a, **_k)
        _unpack_from_ctx()
        return _r
    def _lead_on_far_rim(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.lead_on_far_rim(*_a, **_k)
        _unpack_from_ctx()
        return _r
    def _early_rim_pred(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.early_rim_pred(*_a, **_k)
        _unpack_from_ctx()
        return _r
    def _mid_pack_esc_pred(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.mid_pack_esc_pred(*_a, **_k)
        _unpack_from_ctx()
        return _r
    def _apply_early_rim_hostage(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.apply_early_rim_hostage(*_a, **_k)
        _unpack_from_ctx()
        return _r
    def _endgame_active(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.endgame_active(*_a, **_k)
        _unpack_from_ctx()
        return _r
    def _endgame_hold(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.endgame_hold(*_a, **_k)
        _unpack_from_ctx()
        return _r
    def _mid_serial_throat_ok(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.mid_serial_throat_ok(*_a, **_k)
        _unpack_from_ctx()
        return _r
    def _sticky_lead_key(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.sticky_lead_key(*_a, **_k)
        _unpack_from_ctx()
        return _r
    def _sticky_force_rotate_pick(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.sticky_force_rotate_pick(*_a, **_k)
        _unpack_from_ctx()
        return _r
    def _evacuate_blockers(*_a, **_k):
        _pack_to_ctx()
        _r = ctx.evacuate_blockers(*_a, **_k)
        _unpack_from_ctx()
        return _r
    try:
        if not use_rrsc:
            return None
        if (
            serial_mode
            and serial_lead is None
            and not carrying
            and assigned
        ):
            # Legal 1-step only — no teleport / multi-cell pose writes.
            n_rrsc_ticks += 1
            # Starved pickup under serial: drop back to parallel RRSC.
            # Hard endgame: never OFF — keep single-file until last tasks finish.
            if int(stall) >= 240 and not _endgame_hold():
                print(
                    f"[greed_coop] serial-mode OFF (no-carry) t={now} "
                    f"done={done}/{total} approach={len(assigned)}",
                    flush=True,
                )
                _exit_serial_fleet(cool=300)
                desired = {n: pose[n][:2] for n in names}
                serial_skip_apply = True
            else:
                agv = min(assigned.keys())
                task = assigned[agv]
                st = str(task.get("start_point") or "")
                pad = pickups.get(st)
                door = _pickup_approach(pad) if pad else pose[agv][:2]
                cur = pose[agv][:2]
                desired = {n: pose[n][:2] for n in names}
                path = _bfs_path_cells(cur, door, move_blocked)
                soft_blk = set(move_blocked)
                for n in names:
                    if n == agv:
                        continue
                    soft_blk.add(pose[n][:2])
                clear_path = _bfs_path_cells(cur, door, soft_blk)
                path = clear_path if clear_path else path
                corridor = set(path[:16]) if path else set()
                corridor.add(door)
                occ = {pose[n][:2]: n for n in names}

                def _nudge(other: str, keep: Set[Cell]) -> Optional[Cell]:
                    cell = pose[other][:2]
                    hard: List[Cell] = []
                    soft: List[Cell] = []
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nxt = (cell[0] + dx, cell[1] + dy)
                        if (
                            nxt in move_blocked
                            or not (1 <= nxt[0] <= 20 and 1 <= nxt[1] <= 20)
                            or occ.get(nxt) is not None
                        ):
                            continue
                        (soft if nxt in keep else hard).append(nxt)
                    pool = hard or soft
                    if not pool:
                        return None
                    return min(
                        pool,
                        key=lambda c: (
                            0 if c not in keep else 1,
                            -min((_manh(c, k) for k in keep), default=0),
                            c,
                        ),
                    )

                if cur == door:
                    force_stay.add(agv)
                elif path:
                    nxt = path[0]
                    who = occ.get(nxt)
                    if who is not None and who != agv:
                        nudge = _nudge(who, corridor | {nxt})
                        if nudge is not None:
                            desired[who] = nudge
                            wait_pri[who] = (
                                float(wait_pri.get(who, 0.0)) + 200.0
                            )
                        desired[agv] = cur
                    else:
                        desired[agv] = nxt
                        wait_pri[agv] = (
                            float(wait_pri.get(agv, 0.0)) + 2000.0
                        )
                # Single-file: at most one non-stay desired.
                movers = [
                    n
                    for n in names
                    if desired.get(n, pose[n][:2]) != pose[n][:2]
                ]
                if len(movers) > 1:
                    keep = agv if agv in movers else movers[0]
                    # Prefer clearing the door blocker over the approacher.
                    if path:
                        who = occ.get(path[0])
                        if who in movers:
                            keep = who
                    for n in movers:
                        if n != keep:
                            desired[n] = pose[n][:2]
                last_yielders = set()
                for n in names:
                    blocked_streak[n] = 0
                serial_skip_apply = False
            return desired
        if serial_mode and serial_lead:
            n_rrsc_ticks += 1
            if serial_retreat_ttl > 0:
                serial_retreat_ttl -= 1
            escape_goal.pop(serial_lead, None)
            escape_ttl.pop(serial_lead, None)
            _ltask = carrying.get(serial_lead) or {}
            _lpads = unload_pads(str(_ltask.get("destination") or ""))
            lead_cur = pose[serial_lead][:2]
            lead_goal = lead_cur
            occ = {pose[n][:2]: n for n in names}
            _pad_set = set(_lpads) if _lpads else set()
            # Soft blocks (peers) built early so pad pick can prefer a clear lane.
            soft_blk = set(move_blocked)
            for n in names:
                if n == serial_lead:
                    continue
                cell = pose[n][:2]
                if cell in _pad_set:
                    continue
                soft_blk.add(cell)
            prefer_clear = (
                serial_stuck_ticks >= 16
                or serial_ticks_since_unload >= 80
                or _endgame_active()
            )
            if _lpads:
                cands = sorted(_lpads, key=lambda c: (_manh(lead_cur, c), c))
                lead_goal = cands[0]
                empty_first = sorted(
                    cands,
                    key=lambda c: (
                        0
                        if (
                            occ.get(c) is None or occ.get(c) == serial_lead
                        )
                        else 1,
                        # When stuck/endgame, prefer peer-clear soft path.
                        0
                        if (
                            prefer_clear
                            and (
                                lead_cur == c
                                or _bfs_path_cells(
                                    lead_cur, c, soft_blk - {c}
                                )
                            )
                        )
                        else 1,
                        _manh(lead_cur, c),
                        c,
                    ),
                )
                for c in empty_first:
                    if lead_cur == c or _bfs_path_cells(
                        lead_cur, c, move_blocked
                    ):
                        lead_goal = c
                        break
            goals[serial_lead] = lead_goal
            # Prefer an agent-aware path, but never drop a hard wall path —
            # empty soft BFS used to zero ``path`` and freeze serial forever.
            # Path on move_blocked (walls + station centers); soft adds peers.
            soft_blk.discard(lead_goal)
            hard_path = _bfs_path_cells(lead_cur, lead_goal, move_blocked)
            clear_path = _bfs_path_cells(lead_cur, lead_goal, soft_blk)
            path = clear_path if clear_path else hard_path
            if not path and _lpads:
                for c in sorted(
                    _lpads, key=lambda x: (_manh(lead_cur, x), x)
                ):
                    alt = _bfs_path_cells(lead_cur, c, move_blocked)
                    if alt or lead_cur == c:
                        lead_goal = c
                        goals[serial_lead] = lead_goal
                        path = alt
                        break

            serial_ticks_since_unload += 1
            if serial_last_cell == lead_cur:
                serial_stuck_ticks += 1
            else:
                serial_stuck_ticks = 0
            serial_last_cell = lead_cur

            desired = {n: pose[n][:2] for n in names}
            corridor = set(path[:20]) if path else set()
            corridor.add(lead_goal)
            on_pad = bool(_lpads) and lead_cur in _pad_set
            keep_path: Set[Cell] = set(path[:20]) | {lead_goal} if path else {lead_goal}
            moved_one: Optional[str] = None
            _ldest = str(_ltask.get("destination") or "")
            _lstation = dropoffs.get(_ldest)

            def _is_mono_cell(c: Cell) -> bool:
                """Single-file cell: parallel 1-wide walls OR free-degree ≤2."""
                x, y = int(c[0]), int(c[1])

                def _wall(nx: int, ny: int) -> bool:
                    if not (1 <= nx <= 20 and 1 <= ny <= 20):
                        return True
                    return (nx, ny) in move_blocked

                L, R = _wall(x - 1, y), _wall(x + 1, y)
                U, D = _wall(x, y + 1), _wall(x, y - 1)
                vert = L and R and (not U or not D)
                horiz = U and D and (not L or not R)
                if vert or horiz:
                    return True
                free_n = sum(
                    1
                    for nx, ny in (
                        (x - 1, y),
                        (x + 1, y),
                        (x, y + 1),
                        (x, y - 1),
                    )
                    if not _wall(nx, ny)
                )
                return free_n <= 2

            # Q5: ≥2 consecutive mono on lead approach (synth throats often
            # only length-2 before a pad/station).
            _probe = ([lead_cur] + list(path[:16])) if path else [lead_cur]
            _lane_cells: List[Cell] = []
            _run = 0
            _max_run = 0
            for _c in _probe:
                if _is_mono_cell(_c):
                    _run += 1
                    _lane_cells.append(_c)
                    if _run > _max_run:
                        _max_run = _run
                else:
                    _run = 0
            # Geometry protocol — synth AND dense SH (e.g. SH17 egress tubes).
            _mono_geom = (
                (bool(dense_maze) or bool(serial_pack))
                and (not lifelong_random)
                and int(_max_run) >= 2
                and _env_flag_on("GREED_MONO_LANE", True)
            )
            _lane_set: Set[Cell] = set()
            if _mono_geom:
                _lane_set = set(_lane_cells) | {
                    c for c in keep_path if _is_mono_cell(c)
                }
                if _is_mono_cell(lead_cur):
                    _lane_set.add(lead_cur)
            # Geom match → arm protocol (swap-ban uses _mono_geom always).
            _mono_lane = bool(_mono_geom) and bool(_lane_set)

            # Q6: dead-end dropoff tube (pad cul-de-sac / no mid laterals).
            def _cell_free_deg(c: Cell) -> int:
                x, y = int(c[0]), int(c[1])
                n = 0
                for nx, ny in (
                    (x - 1, y),
                    (x + 1, y),
                    (x, y + 1),
                    (x, y - 1),
                ):
                    if not (1 <= nx <= 20 and 1 <= ny <= 20):
                        continue
                    if (nx, ny) not in move_blocked:
                        n += 1
                return n

            def _has_off_path_lateral(c: Cell, path_set: Set[Cell]) -> bool:
                for n in _neighbors4(c):
                    if n in move_blocked or n in path_set:
                        continue
                    if 1 <= n[0] <= 20 and 1 <= n[1] <= 20:
                        return True
                return False

            # Dead-end shaft: axis-aligned grow from pad (not full BFS path).
            _pad_frees = [
                n
                for n in _neighbors4(lead_goal)
                if n not in move_blocked
                and 1 <= n[0] <= 20
                and 1 <= n[1] <= 20
            ]
            _pad_deg = _cell_free_deg(lead_goal)
            _grown: Set[Cell] = {lead_goal}
            # Pockets past pad (deg≤1).
            for _n in _pad_frees:
                if _cell_free_deg(_n) <= 1:
                    _grown.add(_n)
            # Approach roots: non-pocket pad neighbors.
            # A1: deg≤2 neighbors that only continue a corridor/pocket are
            # NOT true branches (SYN_10603 (6,2) pocket used to kill Q6).
            def _is_true_open_exit(c: Cell) -> bool:
                if _cell_free_deg(c) >= 3:
                    return True
                # Open if it has a free neighbor with deg≥3 (into open floor).
                for n in _neighbors4(c):
                    if n in move_blocked or n == lead_goal:
                        continue
                    if not (1 <= n[0] <= 20 and 1 <= n[1] <= 20):
                        continue
                    if _cell_free_deg(n) >= 3:
                        return True
                return False

            _approach = [
                n
                for n in _pad_frees
                if _cell_free_deg(n) >= 2 and _is_true_open_exit(n)
            ]
            _pocket_cont = [
                n
                for n in _pad_frees
                if _cell_free_deg(n) >= 2 and n not in _approach
            ]
            # Prefer corridor continuation over open-floor branch as shaft root.
            if not _approach and _pocket_cont:
                _approach = list(_pocket_cont)
            # Branchy only if ≥2 non-colinear true-open exits, or deg≥3 pad neigh.
            _pad_has_branch = any(
                _cell_free_deg(n) >= 3 for n in _pad_frees
            )
            if not _pad_has_branch and len(_approach) >= 2:
                _dirs = set()
                for n in _approach:
                    dx = int(n[0]) - int(lead_goal[0])
                    dy = int(n[1]) - int(lead_goal[1])
                    _dirs.add((0 if dx == 0 else (1 if dx > 0 else -1),
                               0 if dy == 0 else (1 if dy > 0 else -1)))
                _pad_has_branch = len(_dirs) >= 2
            if _approach and not _pad_has_branch:
                _root = _approach[0]
                _grown.add(_root)
                # Lock shaft axis to pad→root.
                _axis = 0 if _root[0] == lead_goal[0] else 1
                _fixed = lead_goal[_axis]
                _frontier: List[Cell] = [_root]
                while _frontier:
                    _gc = _frontier.pop()
                    for _n in _neighbors4(_gc):
                        if _n in move_blocked or _n in _grown:
                            continue
                        if not (1 <= _n[0] <= 20 and 1 <= _n[1] <= 20):
                            continue
                        if _n[_axis] != _fixed:
                            continue  # no rim side-steps
                        if _cell_free_deg(_n) > 2:
                            continue
                        _grown.add(_n)
                        # Stop expanding past a cell that opens off-axis.
                        _off = [
                            m
                            for m in _neighbors4(_n)
                            if m not in move_blocked
                            and m not in _grown
                            and 1 <= m[0] <= 20
                            and 1 <= m[1] <= 20
                            and m[_axis] != _fixed
                        ]
                        if _off:
                            continue
                        _frontier.append(_n)
            _tube_set: Set[Cell] = set(_grown)
            # Fold lead approach mono cells into the shaft (SH17 egress).
            if path and (
                int(_pad_deg) <= 1
                or (int(_pad_deg) <= 2 and not _pad_has_branch)
            ):
                for _c in path[:10]:
                    if _is_mono_cell(_c) or _cell_free_deg(_c) <= 2:
                        _tube_set.add(_c)
                if _is_mono_cell(lead_cur) or _cell_free_deg(lead_cur) <= 2:
                    _tube_set.add(lead_cur)
            _no_lat_run = 0
            _max_no_lat = 0
            for _c in sorted(
                _grown, key=lambda c: (_manh(c, lead_goal), c)
            ):
                if _c == lead_goal:
                    continue
                if not _has_off_path_lateral(_c, _tube_set):
                    _no_lat_run += 1
                    if _no_lat_run > _max_no_lat:
                        _max_no_lat = _no_lat_run
                else:
                    _no_lat_run = 0
            # Geometry policy (one owner per tick):
            #   through-mono (max_run≥3) → Q5
            #   else cul-de-sac / classic shaft → Q6
            # A1: pocket neighbors excluded from branch (10603).
            # Pocket + single approach + grown≥2 covers short cul without tip hacks.
            _cul_ok = (
                int(_pad_deg) <= 1
                or (
                    int(_pad_deg) <= 2
                    and (not _pad_has_branch)
                    and len(_approach) <= 1
                    and bool(_pocket_cont)
                    and len(_grown) >= 2
                )
                or (
                    int(_pad_deg) <= 2
                    and (not _pad_has_branch)
                    and int(_max_no_lat) >= 2
                    and len(_grown) >= 3
                )
            )
            _through_mono = (
                bool(_mono_geom)
                and bool(_lane_set)
                and int(_max_run) >= 3
            )
            _dead_end = (
                (bool(dense_maze) or bool(serial_pack))
                and (not lifelong_random)
                and _env_flag_on("GREED_DEADEND_TUBE", True)
                and bool(_cul_ok)
                and (not _through_mono)
            )
            if _dead_end:
                _mono_lane = False
            _rim_anchor: Optional[Cell] = None
            _tube_ord = sorted(
                _tube_set, key=lambda c: (_manh(c, lead_goal), c)
            )
            for _c in _tube_ord:
                if _has_off_path_lateral(_c, _tube_set):
                    _rim_anchor = _c
                    break
            if _rim_anchor is None and _tube_ord:
                _rim_anchor = min(
                    _tube_ord,
                    key=lambda c: (
                        min(c[1] - 1, 20 - c[1], c[0] - 1, 20 - c[0]),
                        c,
                    ),
                )

            # Hole cells: empty neighbors of lead usable by sealed blockers
            # while retreat_ttl holds (lead must not reclaim yet).
            hole: Set[Cell] = set()
            if serial_retreat_ttl > 0:
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    h = (lead_cur[0] + dx, lead_cur[1] + dy)
                    if (
                        h in move_blocked
                        or h == lead_goal
                        or occ.get(h) is not None
                        or not (1 <= h[0] <= 20 and 1 <= h[1] <= 20)
                    ):
                        continue
                    if h in keep_path or _manh(h, lead_goal) <= 2:
                        hole.add(h)

            def _empty_neigh(
                agv: str, *, leave_tube: bool = False
            ) -> List[Cell]:
                cell = pose[agv][:2]
                out: List[Cell] = []
                forbid: Set[Cell] = set()
                if leave_tube and agv not in carrying:
                    forbid |= set(keep_path)
                    forbid.add(lead_goal)
                    if _lstation is not None:
                        forbid.add(_lstation)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    cand = (cell[0] + dx, cell[1] + dy)
                    if (
                        cand in move_blocked
                        or cand == lead_cur
                        or cand in forbid
                        or not (1 <= cand[0] <= 20 and 1 <= cand[1] <= 20)
                    ):
                        continue
                    if occ.get(cand) is None:
                        out.append(cand)
                for h in hole:
                    # Hole is always allowed — it's the unpack exit.
                    if _manh(cell, h) == 1 and h not in out:
                        out.append(h)
                return out

            def _evacuate_pad_sitter() -> bool:
                """Single-pad dead-end: clear station then move pad blocker on it."""
                nonlocal moved_one
                if _lstation is None:
                    return False
                # First clear a foreign body sitting on the station cell.
                st_who = occ.get(_lstation)
                if st_who is not None and st_who != serial_lead:
                    st_cell = pose[st_who][:2]
                    opts: List[Cell] = []
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        cand = (st_cell[0] + dx, st_cell[1] + dy)
                        if (
                            cand in move_blocked
                            or cand == lead_cur
                            or cand == lead_goal
                            or occ.get(cand) is not None
                            or not (1 <= cand[0] <= 20 and 1 <= cand[1] <= 20)
                        ):
                            continue
                        opts.append(cand)
                    if opts:
                        # Prefer leaving the tube entirely.
                        pick = min(
                            opts,
                            key=lambda c: (
                                0 if c not in keep_path else 1,
                                -_manh(c, lead_goal),
                                c,
                            ),
                        )
                        force_stay.discard(st_who)
                        desired[st_who] = pick
                        wait_pri[st_who] = (
                            float(wait_pri.get(st_who, 0.0)) + 12000.0
                        )
                        # Do not clear face_commit — popping every tick
                        # prevents the turn-then-move from ever completing.
                        moved_one = st_who
                        return True
                sitter = occ.get(lead_goal)
                if sitter is None or sitter == serial_lead:
                    return False
                # Already their unload: let pad-yield hand them the lead.
                if sitter in carrying:
                    sp = set(
                        unload_pads(
                            str(
                                (carrying.get(sitter) or {}).get(
                                    "destination"
                                )
                                or ""
                            )
                        )
                    )
                    if lead_goal in sp:
                        return False
                scell = pose[sitter][:2]
                if scell != lead_goal:
                    return False
                # Prefer corridor/hole over station so we don't shove idle
                # agents into a dead-end station that only exits via this pad.
                opts2: List[Cell] = []
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    cand = (scell[0] + dx, scell[1] + dy)
                    if (
                        cand in move_blocked
                        or cand == lead_cur
                        or occ.get(cand) is not None
                        or not (1 <= cand[0] <= 20 and 1 <= cand[1] <= 20)
                    ):
                        continue
                    opts2.append(cand)
                for h in hole:
                    if _manh(scell, h) == 1 and h not in opts2 and h != lead_cur:
                        opts2.append(h)
                if not opts2:
                    return False
                non_st = [c for c in opts2 if c != _lstation]
                pool = non_st or opts2
                pick2 = min(
                    pool,
                    key=lambda c: (
                        0 if c in hole else 1,
                        0 if c not in keep_path else 1,
                        -_manh(c, lead_goal),
                        c,
                    ),
                )
                force_stay.discard(sitter)
                serial_drain_from[sitter] = scell
                desired[sitter] = pick2
                wait_pri[sitter] = float(wait_pri.get(sitter, 0.0)) + 12000.0
                moved_one = sitter
                return True

            def _drain_one() -> bool:
                nonlocal moved_one
                nxt = path[0] if path else lead_goal
                # Prefer occupant of next cell / lead goal.
                pool: List[str] = []
                for must in (nxt, lead_goal):
                    who = occ.get(must)
                    if who is not None and who != serial_lead:
                        leave = who not in carrying
                        if _empty_neigh(who, leave_tube=leave):
                            pool = [who]
                        break
                if not pool:
                    pool = [
                        n
                        for n in names
                        if n != serial_lead
                        and (
                            pose[n][:2] in keep_path
                            or pose[n][:2] == lead_goal
                            or _manh(pose[n][:2], lead_cur) <= 2
                        )
                        and _empty_neigh(
                            n, leave_tube=(n not in carrying)
                        )
                    ]
                if not pool:
                    return False
                best: Optional[Tuple[Tuple, str, Cell]] = None
                for n in pool:
                    cell = pose[n][:2]
                    raw = _empty_neigh(
                        n, leave_tube=(n not in carrying)
                    )
                    prev_from = serial_drain_from.get(n)
                    no_rev = [c for c in raw if c != prev_from] or list(raw)
                    # Own unload pad OK; otherwise forbid returning to lead_goal.
                    own_pads = set()
                    if n in carrying:
                        own_pads = set(
                            unload_pads(
                                str(
                                    (carrying.get(n) or {}).get("destination")
                                    or ""
                                )
                            )
                        )
                    no_goal = [
                        c
                        for c in no_rev
                        if c != lead_goal or c in own_pads
                    ] or list(no_rev)
                    if not no_goal:
                        continue

                    def _tgt_key(c: Cell):
                        # Pad/tube sitter: leave the tube — never bounce
                        # pad↔station (10594). Prefer hole / off-corridor.
                        if cell == lead_goal or cell == nxt:
                            into_approach = (
                                1
                                if (c in keep_path and c != lead_goal)
                                else 0
                            )
                            # Prefer NOT sitting on station (was inverted).
                            on_station = (
                                1
                                if (
                                    _lstation is not None and c == _lstation
                                )
                                else 0
                            )
                            return (
                                into_approach,
                                on_station,
                                0 if c in hole else 1,
                                -_manh(c, lead_goal),
                                c,
                            )
                        off = c not in keep_path
                        return (
                            0 if off else 1,
                            0 if c != lead_goal else 1,
                            1
                            if (
                                _lstation is not None and c == _lstation
                            )
                            else 0,
                            -_manh(c, lead_cur),
                            c,
                        )

                    pick = min(no_goal, key=_tgt_key)
                    score = (
                        0 if cell == lead_goal or cell == nxt else 1,
                        0 if cell in keep_path else 1,
                        _manh(cell, lead_cur),
                        0 if pick not in keep_path else 1,
                        0
                        if (
                            _lstation is not None and pick == _lstation
                        )
                        else 1,
                        n,
                    )
                    if best is None or score < best[0]:
                        best = (score, n, pick)
                if best is None:
                    return False
                _, other, tgt = best
                serial_drain_from[other] = pose[other][:2]
                desired[other] = tgt
                wait_pri[other] = float(wait_pri.get(other, 0.0)) + 9000.0
                moved_one = other
                return True

            def _lead_retreat() -> bool:
                nonlocal moved_one, serial_retreat_ttl
                retreat_opts: List[Cell] = []
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    cand = (lead_cur[0] + dx, lead_cur[1] + dy)
                    if (
                        (path and cand == path[0])
                        or cand in move_blocked
                        or cand in corridor
                        or cand == lead_goal
                        or occ.get(cand) is not None
                        or not (1 <= cand[0] <= 20 and 1 <= cand[1] <= 20)
                    ):
                        continue
                    if _manh(cand, lead_goal) < _manh(lead_cur, lead_goal):
                        continue
                    retreat_opts.append(cand)
                if not retreat_opts:
                    return False
                pick = max(
                    retreat_opts,
                    key=lambda c: (
                        _manh(c, lead_goal),
                        _manh(c, path[0]) if path else 0,
                        c,
                    ),
                )
                desired[serial_lead] = pick
                wait_pri[serial_lead] = (
                    float(wait_pri.get(serial_lead, 0.0)) + 9500.0
                )
                moved_one = serial_lead
                serial_retreat_ttl = max(serial_retreat_ttl, 48)
                return True

            if on_pad and serial_lead in carrying:
                force_stay.add(serial_lead)
                desired[serial_lead] = lead_cur
                # At most one neighbor yields off the pad.
                for other in list(names):
                    if other == serial_lead:
                        continue
                    if _manh(pose[other][:2], lead_cur) > 1:
                        continue
                    opts = _empty_neigh(other)
                    if not opts:
                        continue
                    pick = min(
                        opts,
                        key=lambda c: (
                            0 if c not in keep_path else 1,
                            -_manh(c, lead_cur),
                            c,
                        ),
                    )
                    desired[other] = pick
                    moved_one = other
                    break
            elif (
                occ.get(lead_goal) not in (None, serial_lead)
                and _manh(lead_cur, lead_goal) == 1
                and _lead_retreat()
            ):
                # Dead-end unpack chain: lead vacates approach cell; pad sitter
                # steps into that cell same tick (lead applies first via pri).
                hole_cell = lead_cur
                hole.add(hole_cell)
                sitter = occ.get(lead_goal)
                if (
                    sitter is not None
                    and sitter != serial_lead
                    and _manh(pose[sitter][:2], hole_cell) == 1
                    and hole_cell not in move_blocked
                ):
                    force_stay.discard(sitter)
                    desired[sitter] = hole_cell
                    wait_pri[sitter] = (
                        float(wait_pri.get(sitter, 0.0)) + 12000.0
                    )
                    moved_one = sitter
                elif not _evacuate_pad_sitter():
                    _drain_one()
            elif (
                path
                and occ.get(path[0]) not in (None, serial_lead)
                and occ.get(path[0]) not in carrying
                and _manh(lead_cur, path[0]) == 1
                # Endgame long-stall: retreat↔enter oscillates in 1-wide tubes
                # (10079 Ratchet↔Ironhide). Let endgame shove / alt-pad handle.
                and not (
                    _endgame_active() and serial_ticks_since_unload >= 80
                )
                and _lead_retreat()
            ):
                # Idle on path[0] (10594 Smokescreen): unpack via lead hole
                # instead of shoving them pad↔station forever.
                hole_cell = lead_cur
                hole.add(hole_cell)
                sitter = occ.get(path[0])
                if (
                    sitter is not None
                    and sitter != serial_lead
                    and _manh(pose[sitter][:2], hole_cell) == 1
                    and hole_cell not in move_blocked
                ):
                    force_stay.discard(sitter)
                    desired[sitter] = hole_cell
                    wait_pri[sitter] = (
                        float(wait_pri.get(sitter, 0.0)) + 12000.0
                    )
                    wait_pri[serial_lead] = max(
                        float(wait_pri.get(serial_lead, 0.0)),
                        float(wait_pri.get(sitter, 0.0)) + 100.0,
                    )
                    # Park them away so they don't bounce back onto the path
                    # when hole-hold expires.
                    park_c = home.get(sitter)
                    if park_c is not None:
                        escape_goal[sitter] = park_c
                        escape_ttl[sitter] = 240
                    serial_retreat_ttl = max(int(serial_retreat_ttl), 96)
                    moved_one = sitter
                else:
                    _drain_one()
            # Only freeze lead to evacuate when the unload pad itself is held.
            # Station-only squatters must NOT steal the mover slot while pad is
            # free (10594: Smokescreen@station forever blocked Hound@approach).
            elif (
                occ.get(lead_goal) not in (None, serial_lead)
                and _evacuate_pad_sitter()
            ):
                desired[serial_lead] = lead_cur
            elif path:
                nxt = path[0]
                blocker = occ.get(nxt)
                if (
                    blocker is not None
                    and blocker != serial_lead
                    and blocker in carrying
                    and int(now) >= int(serial_rotate_cool_until)
                ):
                    b_pads = set(
                        unload_pads(
                            str(
                                (carrying.get(blocker) or {}).get(
                                    "destination"
                                )
                                or ""
                            )
                        )
                    )
                    # Only yield when blocker already sits on their unload pad.
                    if nxt in b_pads:
                        serial_lead = blocker
                        serial_stuck_ticks = 0
                        serial_last_cell = None
                        serial_retreat_ttl = 0
                        lead_cur = pose[serial_lead][:2]
                        force_stay.add(serial_lead)
                        desired[serial_lead] = lead_cur
                        path = []
                        blocker = None
                        serial_rotate_cool_until = int(now) + 80

                if path and not (
                    lead_cur in _pad_set and serial_lead in carrying
                ):
                    nxt_cell = path[0]
                    nxt_free = occ.get(nxt_cell) in (None, serial_lead)
                    # Clear hole-hold when the next step is open near the pad —
                    # never retreat again while waiting out ttl (tube oscillation).
                    if nxt_free and (
                        nxt_cell == lead_goal
                        or _manh(lead_cur, lead_goal) <= 2
                    ):
                        serial_retreat_ttl = 0
                    can_resume = bool(nxt_free and serial_retreat_ttl <= 0)
                    if can_resume:
                        desired[serial_lead] = nxt_cell
                        wait_pri[serial_lead] = (
                            float(wait_pri.get(serial_lead, 0.0)) + 2000.0
                        )
                        moved_one = serial_lead
                    elif nxt_free:
                        # Hole-hold: stay put, but keep draining pad/tube sitters
                        # into the free hole (else Jazz@pad+Prowl@station freezes).
                        desired[serial_lead] = lead_cur
                        if not _evacuate_pad_sitter():
                            if _drain_one():
                                serial_retreat_ttl = min(
                                    serial_retreat_ttl, 2
                                )
                    else:
                        desired[serial_lead] = lead_cur
                        nxt_who = occ.get(nxt_cell)
                        parked = False
                        # Idle with park-away: step toward home, not pad/station.
                        if (
                            nxt_who is not None
                            and nxt_who != serial_lead
                            and nxt_who not in carrying
                            and nxt_who in escape_goal
                        ):
                            park = escape_goal[nxt_who]
                            cur_b = pose[nxt_who][:2]
                            step = _bfs_path_cells(
                                cur_b, park, move_blocked
                            )
                            cand = step[0] if step else None
                            if cand is not None and (
                                cand == lead_goal
                                or (
                                    _lstation is not None
                                    and cand == _lstation
                                )
                            ):
                                alt = [
                                    c
                                    for c in _empty_neigh(nxt_who)
                                    if c != lead_goal and c != _lstation
                                ]
                                if alt:
                                    cand = max(
                                        alt,
                                        key=lambda c: _manh(c, lead_goal),
                                    )
                                else:
                                    cand = None
                            if cand is not None and occ.get(cand) in (
                                None,
                                nxt_who,
                            ):
                                force_stay.discard(nxt_who)
                                desired[nxt_who] = cand
                                wait_pri[nxt_who] = (
                                    float(wait_pri.get(nxt_who, 0.0))
                                    + 12000.0
                                )
                                moved_one = nxt_who
                                parked = True
                        if not parked:
                            drained = _drain_one()
                            if drained:
                                serial_retreat_ttl = min(
                                    serial_retreat_ttl, 2
                                )
                            else:
                                sealed = (
                                    nxt_who is not None
                                    and nxt_who != serial_lead
                                    and not _empty_neigh(nxt_who)
                                )
                                if sealed or serial_stuck_ticks >= 6:
                                    _lead_retreat()
            elif (
                serial_lead in carrying
                and not on_pad
                and serial_stuck_ticks >= 4
            ):
                # No path (boxed): still drain neighbors / retreat legally.
                desired[serial_lead] = lead_cur
                if not _drain_one():
                    _lead_retreat()

            # Enforce single-file, except a 2-agent chain: lead retreats out of
            # a cell that the pad/tube sitter is entering (dead-end unpack).
            movers = [
                n
                for n in names
                if desired.get(n, pose[n][:2]) != pose[n][:2]
            ]
            if len(movers) > 1:
                chain_ok = False
                if (
                    serial_lead in movers
                    and moved_one is not None
                    and moved_one in movers
                    and moved_one != serial_lead
                ):
                    lead_dst = desired.get(serial_lead, lead_cur)
                    sit_dst = desired.get(moved_one, pose[moved_one][:2])
                    # Lead leaves cell C; sitter enters C.
                    if sit_dst == lead_cur and lead_dst != lead_cur:
                        chain_ok = True
                        # Lead must apply first (higher wait_pri).
                        wait_pri[serial_lead] = max(
                            float(wait_pri.get(serial_lead, 0.0)),
                            float(wait_pri.get(moved_one, 0.0)) + 100.0,
                        )
                if not chain_ok:
                    keep = moved_one if moved_one in movers else movers[0]
                    for n in movers:
                        if n != keep:
                            desired[n] = pose[n][:2]

            def _serial_shove_blocker(
                blk: str,
                *,
                tag: str,
                allow_lead_swap: Optional[bool] = None,
            ) -> bool:
                """Drive path blocker off keep_path; shared by endgame + mid."""
                nonlocal moved_one, serial_retreat_ttl
                if blk is None or blk == serial_lead:
                    return False
                bcell = pose[blk][:2]
                neigh = []
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    cand = (bcell[0] + dx, bcell[1] + dy)
                    if (
                        cand in move_blocked
                        or cand == lead_goal
                        or (
                            _lstation is not None and cand == _lstation
                        )
                        or not (
                            1 <= cand[0] <= 20 and 1 <= cand[1] <= 20
                        )
                    ):
                        continue
                    if cand == lead_cur or occ.get(cand) is None:
                        neigh.append(cand)
                off = [c for c in neigh if c not in keep_path]
                pool = off or neigh
                pick_step = None
                if pool:
                    cand = min(
                        pool,
                        key=lambda c: (
                            0 if c not in keep_path else 1,
                            -_manh(c, lead_goal),
                            c,
                        ),
                    )
                    # Long stall / mono through-lane: never swap into lead_cur.
                    # Dead-end tubes (Q6) ALLOW swap/chain — only exit.
                    # Explicit True forces allow; False/None keep deadend default.
                    _allow_swap = bool(_dead_end) or (
                        allow_lead_swap is True
                    )
                    _ban_lead_swap = (not _allow_swap) and (
                        serial_ticks_since_unload >= 80 or _mono_geom
                    )
                    if cand == lead_cur and _ban_lead_swap:
                        park_c = home.get(blk)
                        step_home = None
                        if park_c is not None:
                            hp = _bfs_path_cells(
                                bcell, park_c, move_blocked
                            )
                            if hp and occ.get(hp[0]) in (None, blk):
                                step_home = hp[0]
                        if step_home is not None and step_home != lead_cur:
                            pick_step = step_home
                        else:
                            away = [
                                c
                                for c in neigh
                                if c != lead_cur and c not in keep_path
                            ] or [c for c in neigh if c != lead_cur]
                            if away:
                                pick_step = max(
                                    away,
                                    key=lambda c: (_manh(c, lead_goal), c),
                                )
                    elif cand == lead_cur and not _ban_lead_swap:
                        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            lc = (lead_cur[0] + dx, lead_cur[1] + dy)
                            if (
                                lc in move_blocked
                                or lc == bcell
                                or lc == lead_goal
                                or occ.get(lc) is not None
                                or not (
                                    1 <= lc[0] <= 20 and 1 <= lc[1] <= 20
                                )
                            ):
                                continue
                            desired[serial_lead] = lc
                            wait_pri[serial_lead] = (
                                float(wait_pri.get(serial_lead, 0.0))
                                + 9500.0
                            )
                            pick_step = lead_cur
                            serial_retreat_ttl = 2
                            break
                    else:
                        pick_step = cand
                if pick_step is None:
                    return False
                # Q5: never swap into lead on through mono; Q6 dead-end allows.
                if _mono_geom and (not _dead_end) and pick_step == lead_cur:
                    return False
                force_stay.discard(blk)
                face_commit.pop(blk, None)
                desired[blk] = pick_step
                wait_pri[blk] = float(wait_pri.get(blk, 0.0)) + 15000.0
                if pick_step != lead_cur:
                    desired[serial_lead] = lead_cur
                moved_one = blk
                park_c = home.get(blk)
                if park_c is not None:
                    escape_goal[blk] = park_c
                    escape_ttl[blk] = 300
                for n in names:
                    if n not in (serial_lead, blk):
                        desired[n] = pose[n][:2]
                if now % 100 == 0:
                    print(
                        f"[greed_coop] {tag} shove t={now} "
                        f"who={blk} to={pick_step} done={done}/{total}",
                        flush=True,
                    )
                return True

            def _clear_path0_blocker(
                blk: str,
                tag: str,
                *,
                allow_lead_swap: bool = False,
                peel_carriers: bool = False,
            ) -> bool:
                """Single path0 clear entry (endgame/mid/tube/last-two)."""
                if blk is None or blk == serial_lead:
                    return False
                if peel_carriers:
                    if blk not in carrying:
                        return _serial_shove_blocker(
                            blk, tag=tag, allow_lead_swap=allow_lead_swap
                        )
                    if not _env_flag_on("GREED_MID_SAME_DEST_PEEL", True):
                        return False
                    _rem_now = max(0, int(total) - int(done))
                    _handoff = int(now) < int(geom_handoff_until)
                    if _rem_now <= 10 and not _handoff:
                        return False
                    # Match pre-refactor mid-corridor since gate.
                    if (
                        serial_ticks_since_unload < 200
                        and not _handoff
                    ):
                        return False
                    if len(carrying) < 2:
                        return False
                    _lead_dest = str(_ltask.get("destination") or "")
                    _blk_dest = str(
                        (carrying.get(blk) or {}).get("destination") or ""
                    )
                    _same = bool(_lead_dest) and _lead_dest == _blk_dest
                    _on_path = pose[blk][:2] in keep_path
                    if not (_same or _on_path):
                        return False
                    if "same-dest" not in tag:
                        tag = f"{tag}-same-dest"
                return _serial_shove_blocker(
                    blk, tag=tag, allow_lead_swap=allow_lead_swap
                )

            def _peel_mid_path0(*, since_ok: bool = True) -> bool:
                """Idle or same-dest peel of path[0]; shared mid + tube-hold."""
                if not path or not since_ok:
                    return False
                blk = occ.get(path[0])
                if blk is None or blk == serial_lead:
                    return False
                return _clear_path0_blocker(
                    blk, tag="mid-corridor", peel_carriers=True
                )

            # Q6 dead-end tube: lead retreats to rim first, then cascade
            # occupants rim-ward (allow chain-swap). Overrides Q5 here.
            if _dead_end and _tube_set and serial_lead is not None:
                _rim = _rim_anchor or lead_cur

                def _toward_rim_step(
                    who: str, *, allow_lead_cell: bool = False
                ) -> Optional[Cell]:
                    bcell = pose[who][:2]
                    opts: List[Cell] = []
                    for c in _neighbors4(bcell):
                        if c in move_blocked:
                            continue
                        if not (1 <= c[0] <= 20 and 1 <= c[1] <= 20):
                            continue
                        # Don't walk onto pad while unpacking (except leave it).
                        if c == lead_goal and bcell != lead_goal:
                            continue
                        occ_who = occ.get(c)
                        if occ_who not in (None, who):
                            if not (
                                allow_lead_cell
                                and occ_who == serial_lead
                                and c == lead_cur
                            ):
                                continue
                        opts.append(c)
                    if not opts:
                        return None
                    return min(
                        opts,
                        key=lambda c: (
                            0 if c not in _tube_set else 1,
                            _manh(c, _rim),
                            0
                            if not (
                                _cell_free_deg(c) <= 1
                                and _manh(c, lead_goal) <= 1
                            )
                            else 1,
                            c,
                        ),
                    )

                def _in_tube_interior(c: Cell) -> bool:
                    if c not in _tube_set:
                        return False
                    if c == lead_goal or _cell_free_deg(c) <= 1:
                        return True
                    # Rim cell with lateral is an exit, not an occupant seat.
                    return not _has_off_path_lateral(c, _tube_set)

                _occupants = [
                    n
                    for n in names
                    if n != serial_lead and _in_tube_interior(pose[n][:2])
                ]
                _path_blk = bool(
                    path and occ.get(path[0]) not in (None, serial_lead)
                )
                _need_unpack = bool(_occupants or _path_blk)
                if _need_unpack:
                    _did = False
                    if (
                        lead_cur in _tube_set
                        and _occupants
                        and not on_pad
                    ):
                        _lopts: List[Cell] = []
                        for c in _neighbors4(lead_cur):
                            if (
                                c in move_blocked
                                or c == lead_goal
                                or (path and c == path[0])
                                or occ.get(c) is not None
                                or not (
                                    1 <= c[0] <= 20 and 1 <= c[1] <= 20
                                )
                            ):
                                continue
                            _lopts.append(c)
                        if _lopts:
                            _lpick = min(
                                _lopts,
                                key=lambda c: (
                                    0 if c not in _tube_set else 1,
                                    _manh(c, _rim),
                                    -_manh(c, lead_goal),
                                    c,
                                ),
                            )
                            desired[serial_lead] = _lpick
                            wait_pri[serial_lead] = (
                                float(wait_pri.get(serial_lead, 0.0))
                                + 14000.0
                            )
                            force_stay.discard(serial_lead)
                            moved_one = serial_lead
                            serial_retreat_ttl = max(
                                int(serial_retreat_ttl), 32
                            )
                            _did = True
                            for n in sorted(
                                _occupants,
                                key=lambda a: (
                                    _manh(pose[a][:2], lead_goal),
                                    a,
                                ),
                            ):
                                if _manh(pose[n][:2], lead_cur) != 1:
                                    continue
                                force_stay.discard(n)
                                desired[n] = lead_cur
                                wait_pri[n] = (
                                    float(wait_pri.get(n, 0.0)) + 16000.0
                                )
                                park_c = home.get(n)
                                if park_c is not None:
                                    escape_goal[n] = park_c
                                    escape_ttl[n] = max(
                                        int(escape_ttl.get(n, 0)), 800
                                    )
                                break
                    if not _did and _occupants:
                        _deep = min(
                            _occupants,
                            key=lambda a: (
                                _manh(pose[a][:2], lead_goal),
                                a,
                            ),
                        )
                        _step = _toward_rim_step(
                            _deep, allow_lead_cell=True
                        )
                        if _step is not None:
                            if _step == lead_cur:
                                if _lead_retreat():
                                    force_stay.discard(_deep)
                                    desired[_deep] = lead_cur
                                    wait_pri[_deep] = (
                                        float(wait_pri.get(_deep, 0.0))
                                        + 16000.0
                                    )
                                    moved_one = _deep
                                    _did = True
                            else:
                                force_stay.discard(_deep)
                                face_commit.pop(_deep, None)
                                desired[_deep] = _step
                                wait_pri[_deep] = (
                                    float(wait_pri.get(_deep, 0.0))
                                    + 16000.0
                                )
                                park_c = home.get(_deep)
                                if park_c is not None:
                                    escape_goal[_deep] = park_c
                                    escape_ttl[_deep] = max(
                                        int(escape_ttl.get(_deep, 0)), 800
                                    )
                                if moved_one is None:
                                    moved_one = _deep
                                _did = True
                    # Path blocker even if not yet classified as tube occupant.
                    if not _did and _path_blk:
                        blk0 = occ.get(path[0]) if path else None
                        if (
                            blk0 is not None
                            and blk0 != serial_lead
                            and moved_one is None
                        ):
                            if _clear_path0_blocker(
                                blk0,
                                tag="deadend-tube",
                                allow_lead_swap=True,
                            ):
                                _did = True
                            else:
                                # Force rim-ward step for the blocker.
                                _step_b = _toward_rim_step(
                                    blk0, allow_lead_cell=True
                                )
                                if _step_b is not None and _step_b != lead_cur:
                                    force_stay.discard(blk0)
                                    face_commit.pop(blk0, None)
                                    desired[blk0] = _step_b
                                    wait_pri[blk0] = (
                                        float(wait_pri.get(blk0, 0.0))
                                        + 16000.0
                                    )
                                    moved_one = blk0
                                    _did = True
                                elif _lead_retreat():
                                    force_stay.discard(blk0)
                                    desired[blk0] = lead_cur
                                    wait_pri[blk0] = (
                                        float(wait_pri.get(blk0, 0.0))
                                        + 16000.0
                                    )
                                    moved_one = blk0
                                    _did = True
                    for n in names:
                        if n == serial_lead:
                            continue
                        nxt = desired.get(n, pose[n][:2])
                        if (
                            nxt in _tube_set
                            and pose[n][:2] not in _tube_set
                        ):
                            desired[n] = pose[n][:2]
                            force_stay.add(n)
                    if _did:
                        deadend_unpack_n += 1
                        if now % 50 == 0 or deadend_unpack_n <= 4:
                            print(
                                f"[greed_coop] deadend-unpack t={now} "
                                f"lead={serial_lead} pos={lead_cur} "
                                f"goal={lead_goal} occ={_occupants} "
                                f"pad_deg={_pad_deg} "
                                f"done={done}/{total}",
                                flush=True,
                            )
                elif path and occ.get(path[0]) in (None, serial_lead):
                    # Tube clear: lead advances alone.
                    for n in names:
                        if n == serial_lead:
                            continue
                        if n in carrying and pose[n][:2] not in _tube_set:
                            force_stay.add(n)
                        nxt = desired.get(n, pose[n][:2])
                        if (
                            nxt in _tube_set
                            and pose[n][:2] not in _tube_set
                        ):
                            desired[n] = pose[n][:2]
                            force_stay.add(n)
                    desired[serial_lead] = path[0]
                    wait_pri[serial_lead] = (
                        float(wait_pri.get(serial_lead, 0.0)) + 12000.0
                    )
                    if moved_one is None:
                        moved_one = serial_lead

            # Q5 mono-lane protocol: only lead may occupy 1-wide segment.
            # B4: deadend XOR mono — `_dead_end` already forces `_mono_lane=False`.
            if (
                _mono_lane
                and (not _dead_end)
                and _lane_set
                and serial_lead is not None
            ):
                _intruders = [
                    n
                    for n in names
                    if n != serial_lead
                    and (
                        pose[n][:2] in _lane_set
                        or (
                            pose[n][:2] in keep_path
                            and _is_mono_cell(pose[n][:2])
                        )
                    )
                ]
                _evac_who: List[str] = []
                for n in _intruders:
                    bcell = pose[n][:2]
                    park_c = home.get(n)
                    step = None
                    rev = [
                        c
                        for c in _neighbors4(bcell)
                        if c not in move_blocked
                        and c != lead_cur
                        and c != lead_goal
                        and occ.get(c) in (None, n)
                        and 1 <= c[0] <= 20
                        and 1 <= c[1] <= 20
                    ]
                    if rev:
                        step = max(
                            rev,
                            key=lambda c: (
                                0 if c not in _lane_set else 1,
                                0 if c not in keep_path else 1,
                                _manh(c, lead_goal),
                                c,
                            ),
                        )
                    if step is None and park_c is not None:
                        hp = _bfs_path_cells(bcell, park_c, move_blocked)
                        if (
                            hp
                            and occ.get(hp[0]) in (None, n)
                            and hp[0] != lead_cur
                        ):
                            step = hp[0]
                    if step is None:
                        force_stay.add(n)
                        desired[n] = bcell
                        continue
                    force_stay.discard(n)
                    face_commit.pop(n, None)
                    desired[n] = step
                    wait_pri[n] = float(wait_pri.get(n, 0.0)) + 17000.0
                    if park_c is not None:
                        escape_goal[n] = park_c
                        escape_ttl[n] = max(int(escape_ttl.get(n, 0)), 800)
                    if moved_one is None:
                        moved_one = n
                    _evac_who.append(n)
                if path and occ.get(path[0]) not in (None, serial_lead):
                    desired[serial_lead] = lead_cur
                    blk0 = occ.get(path[0])
                    if (
                        blk0 is not None
                        and blk0 != serial_lead
                        and moved_one is None
                    ):
                        if not _serial_shove_blocker(blk0, tag="mono-lane"):
                            force_stay.add(blk0)
                            desired[blk0] = pose[blk0][:2]
                elif path and occ.get(path[0]) in (None, serial_lead):
                    for n in names:
                        if n == serial_lead:
                            continue
                        if n in carrying or pose[n][:2] in _lane_set:
                            if desired.get(n, pose[n][:2]) in _lane_set:
                                pass
                            else:
                                force_stay.add(n)
                    desired[serial_lead] = path[0]
                    wait_pri[serial_lead] = (
                        float(wait_pri.get(serial_lead, 0.0)) + 12000.0
                    )
                    if moved_one is None:
                        moved_one = serial_lead
                for n in names:
                    if n == serial_lead:
                        continue
                    nxt = desired.get(n, pose[n][:2])
                    if nxt in _lane_set and pose[n][:2] not in _lane_set:
                        desired[n] = pose[n][:2]
                        force_stay.add(n)
                if _evac_who:
                    mono_lane_evac_n += 1
                    if now % 50 == 0 or mono_lane_evac_n <= 3:
                        print(
                            f"[greed_coop] mono-lane-evac t={now} "
                            f"who={_evac_who} run={_max_run} "
                            f"done={done}/{total}",
                            flush=True,
                        )

            # Endgame: never stay in hole-hold forever — clear ttl and push.
            if _endgame_active() and serial_ticks_since_unload >= 120:
                serial_retreat_ttl = 0
            # Endgame: if path[0] free, always advance lead alone.
            if (
                _endgame_active()
                and path
                and occ.get(path[0]) in (None, serial_lead)
            ):
                for n in names:
                    desired[n] = pose[n][:2]
                desired[serial_lead] = path[0]
                wait_pri[serial_lead] = (
                    float(wait_pri.get(serial_lead, 0.0)) + 8000.0
                )
                moved_one = serial_lead
                serial_retreat_ttl = 0
            # Endgame unstick: drive occupied path[0] blocker off corridor.
            elif _endgame_active() and path and (
                serial_stuck_ticks >= 24
                or serial_ticks_since_unload >= 200
            ):
                blk = occ.get(path[0])
                if blk is not None and blk != serial_lead:
                    _clear_path0_blocker(blk, tag="endgame")
            # Mid throat: peel path[0] only when no Q5/Q6 owns the tick.
            elif (
                _mid_serial_throat_ok()
                and _env_flag_on("GREED_MID_CORRIDOR_SHOVE", True)
                and path
                and (not _mono_lane)
                and (not _dead_end)
                and (
                    serial_stuck_ticks >= 24
                    or serial_ticks_since_unload >= 160
                )
            ):
                _peel_mid_path0(since_ok=True)
            # v12 P1: path[0] occupied ≥200 ticks → one-shot home swap-retreat.
            if path and serial_lead is not None:
                _p0 = occ.get(path[0])
                if _p0 is not None and _p0 != serial_lead:
                    if path0_block_who == _p0:
                        path0_block_ticks += 1
                    else:
                        path0_block_who = _p0
                        path0_block_ticks = 1
                else:
                    path0_block_who = None
                    path0_block_ticks = 0
            _sticky_epoch = (
                int(mid_serial_sticky_done) >= 0
                and int(done) == int(mid_serial_sticky_done)
            )
            if (
                serial_mode
                and path
                and path0_block_who is not None
                and path0_block_ticks >= 200
                and swap_retreat_n < 2
                and (
                    _sticky_epoch
                    or _endgame_active()
                    or _endgame_hold()
                    or (
                        bool(dense_maze)
                        and int(done) < 40
                        and serial_ticks_since_unload >= 600
                    )
                )
                and bool(is_synth)
                and _env_flag_on("GREED_SWAP_RETREAT", True)
            ):
                _blk = path0_block_who
                _bcell = pose[_blk][:2]
                park_c = home.get(_blk)
                step_home = None
                if park_c is not None:
                    hp = _bfs_path_cells(_bcell, park_c, move_blocked)
                    if hp and occ.get(hp[0]) in (None, _blk, serial_lead):
                        step_home = hp[0]
                if step_home is None:
                    _clear_path0_blocker(_blk, tag="swap-retreat")
                else:
                    force_stay.discard(_blk)
                    face_commit.pop(_blk, None)
                    desired[_blk] = step_home
                    wait_pri[_blk] = float(wait_pri.get(_blk, 0.0)) + 16000.0
                    desired[serial_lead] = lead_cur
                    wait_pri[serial_lead] = (
                        float(wait_pri.get(serial_lead, 0.0)) + 9000.0
                    )
                    for n in names:
                        if n not in (serial_lead, _blk):
                            desired[n] = pose[n][:2]
                    if park_c is not None:
                        escape_goal[_blk] = park_c
                        escape_ttl[_blk] = max(
                            int(escape_ttl.get(_blk, 0)), 800
                        )
                swap_retreat_n += 1
                path0_block_ticks = 0
                print(
                    f"[greed_coop] swap-retreat t={now} who={_blk} "
                    f"n={swap_retreat_n} done={done}/{total}",
                    flush=True,
                )
            # v12 P3: rem≤2 last-two clear (lower since gate than LTH fallback).
            _rem_now_p3 = max(0, int(total) - int(done))
            if (
                serial_mode
                and _endgame_hold()
                and _rem_now_p3 <= 2
                and path
                and bool(is_synth)
                and _env_flag_on("GREED_LAST_TWO_CLEAR", True)
                and serial_ticks_since_unload >= 200
                and now % 50 == 0
            ):
                _can_adv_p3 = occ.get(path[0]) in (None, serial_lead)
                if not _can_adv_p3:
                    _cleared2 = []
                    for cell in list(path[:4]):
                        blk = occ.get(cell)
                        if blk is None or blk == serial_lead:
                            continue
                        park_c = home.get(blk)
                        if park_c is not None:
                            escape_goal[blk] = park_c
                            escape_ttl[blk] = max(
                                int(escape_ttl.get(blk, 0)), 600
                            )
                        force_stay.discard(blk)
                        face_commit.pop(blk, None)
                        _clear_path0_blocker(blk, tag="last-two")
                        _cleared2.append(blk)
                    if _cleared2:
                        print(
                            f"[greed_coop] last-two-evac t={now} "
                            f"who={_cleared2} done={done}/{total}",
                            flush=True,
                        )
            # Endgame serial deadlock → release to parallel RRSC.
            # rem<=1 keeps LTH hold/fallback thresholds unchanged.
            if (
                serial_mode
                and _endgame_active()
                and serial_ticks_since_unload >= 400
                and int(done) < int(total)
            ):
                _rem_eg = max(0, int(total) - int(done))
                _can_adv = bool(
                    path and occ.get(path[0]) in (None, serial_lead)
                )
                _fb_ticks = 600
                try:
                    _fb_ticks = max(
                        200,
                        int(
                            os.environ.get(
                                "GREED_LAST_TASK_FALLBACK_TICKS", "600"
                            )
                            or 600
                        ),
                    )
                except Exception:  # noqa: BLE001
                    _fb_ticks = 600
                if (
                    _env_flag_on("GREED_LAST_TASK_HOLD", True)
                    and _endgame_hold()
                    and _rem_eg <= 1
                    and path
                ):
                    _cur_manh = (
                        min(_manh(lead_cur, p) for p in _lpads)
                        if _lpads
                        else 99
                    )
                    if last_task_hold_t0 <= 0:
                        last_task_hold_t0 = int(now)
                        last_task_hold_best_manh = int(_cur_manh)
                    elif int(_cur_manh) < int(last_task_hold_best_manh):
                        # Only true approach to pad resets age (±1 thrash
                        # with same Manh must NOT refresh the window).
                        last_task_hold_t0 = int(now)
                        last_task_hold_best_manh = int(_cur_manh)
                    _hold_age = int(now) - int(last_task_hold_t0)
                    # P3: clear keep_path[:3] blockers (14228 multi-blocker).
                    if not _can_adv:
                        _cleared = []
                        for cell in list(path[:3]):
                            blk = occ.get(cell)
                            if blk is None or blk == serial_lead:
                                continue
                            park_c = home.get(blk)
                            if park_c is not None:
                                escape_goal[blk] = park_c
                                escape_ttl[blk] = max(
                                    int(escape_ttl.get(blk, 0)), 500
                                )
                            force_stay.discard(blk)
                            face_commit.pop(blk, None)
                            _clear_path0_blocker(blk, tag="endgame-last")
                            _cleared.append(blk)
                        if _cleared and now % 100 == 0:
                            print(
                                f"[greed_coop] endgame-last-evac "
                                f"t={now} who={_cleared} manh={_cur_manh} "
                                f"age={_hold_age} done={done}/{total}",
                                flush=True,
                            )
                    # Timed fallback when no Manh progress — long ban so
                    # hard-hold rem<=2 cannot immediately re-enter (12258).
                    if _hold_age >= int(_fb_ticks):
                        _ban = 2500
                        try:
                            _ban = max(
                                800,
                                int(
                                    os.environ.get(
                                        "GREED_LAST_TASK_BAN", "2500"
                                    )
                                    or 2500
                                ),
                            )
                        except Exception:  # noqa: BLE001
                            _ban = 2500
                        last_task_fallback_n += 1
                        if (
                            serial_lead is not None
                            and last_task_fallback_n >= 3
                        ):
                            serial_skip_leads.add(serial_lead)
                        print(
                            f"[greed_coop] serial-mode OFF "
                            f"(last-task-fallback) t={now} "
                            f"age={_hold_age} manh={_cur_manh} "
                            f"ban={_ban} n={last_task_fallback_n} "
                            f"done={done}/{total}",
                            flush=True,
                        )
                        serial_endgame_ban_until = int(now) + int(_ban)
                        _exit_serial_fleet(cool=max(400, int(_ban) // 2))
                        serial_skip_apply = True
                    elif _can_adv:
                        for n in names:
                            desired[n] = pose[n][:2]
                        desired[serial_lead] = path[0]
                        wait_pri[serial_lead] = (
                            float(wait_pri.get(serial_lead, 0.0)) + 12000.0
                        )
                        moved_one = serial_lead
                        serial_retreat_ttl = 0
                        if now % 100 == 0:
                            print(
                                f"[greed_coop] endgame last-task advance "
                                f"t={now} manh={_cur_manh} age={_hold_age} "
                                f"done={done}/{total}",
                                flush=True,
                            )
                else:
                    last_task_hold_t0 = 0
                    last_task_hold_best_manh = 99
                    print(
                        f"[greed_coop] serial-mode OFF (endgame-unstuck) "
                        f"t={now} done={done}/{total} "
                        f"since={serial_ticks_since_unload}",
                        flush=True,
                    )
                    serial_endgame_ban_until = int(now) + 800
                    _exit_serial_fleet(cool=400)
                    serial_skip_apply = True
            def _serial_shove_blocker(
                blk: str,
                *,
                tag: str,
                allow_lead_swap: Optional[bool] = None,
            ) -> bool:
                """Drive path blocker off keep_path; shared by endgame + mid."""
                nonlocal moved_one, serial_retreat_ttl
                if blk is None or blk == serial_lead:
                    return False
                bcell = pose[blk][:2]
                neigh = []
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    cand = (bcell[0] + dx, bcell[1] + dy)
                    if (
                        cand in move_blocked
                        or cand == lead_goal
                        or (
                            _lstation is not None and cand == _lstation
                        )
                        or not (
                            1 <= cand[0] <= 20 and 1 <= cand[1] <= 20
                        )
                    ):
                        continue
                    if cand == lead_cur or occ.get(cand) is None:
                        neigh.append(cand)
                off = [c for c in neigh if c not in keep_path]
                pool = off or neigh
                pick_step = None
                if pool:
                    cand = min(
                        pool,
                        key=lambda c: (
                            0 if c not in keep_path else 1,
                            -_manh(c, lead_goal),
                            c,
                        ),
                    )
                    # Match earlier helper: dead-end / explicit True may swap.
                    _allow_swap = bool(_dead_end) or (allow_lead_swap is True)
                    _ban_lead_swap = (not _allow_swap) and (
                        serial_ticks_since_unload >= 80 or _mono_geom
                    )
                    # Long stall / mono: never swap into lead_cur — tube oscillation.
                    if cand == lead_cur and _ban_lead_swap:
                        park_c = home.get(blk)
                        step_home = None
                        if park_c is not None:
                            hp = _bfs_path_cells(
                                bcell, park_c, move_blocked
                            )
                            if hp and occ.get(hp[0]) in (None, blk):
                                step_home = hp[0]
                        if step_home is not None and step_home != lead_cur:
                            pick_step = step_home
                        else:
                            away = [
                                c
                                for c in neigh
                                if c != lead_cur and c not in keep_path
                            ] or [c for c in neigh if c != lead_cur]
                            if away:
                                pick_step = max(
                                    away,
                                    key=lambda c: (_manh(c, lead_goal), c),
                                )
                    elif cand == lead_cur:
                        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            lc = (lead_cur[0] + dx, lead_cur[1] + dy)
                            if (
                                lc in move_blocked
                                or lc == bcell
                                or lc == lead_goal
                                or occ.get(lc) is not None
                                or not (
                                    1 <= lc[0] <= 20 and 1 <= lc[1] <= 20
                                )
                            ):
                                continue
                            desired[serial_lead] = lc
                            wait_pri[serial_lead] = (
                                float(wait_pri.get(serial_lead, 0.0))
                                + 9500.0
                            )
                            pick_step = lead_cur
                            serial_retreat_ttl = 2
                            break
                    else:
                        pick_step = cand
                if pick_step is None:
                    return False
                force_stay.discard(blk)
                face_commit.pop(blk, None)
                desired[blk] = pick_step
                wait_pri[blk] = float(wait_pri.get(blk, 0.0)) + 15000.0
                if pick_step != lead_cur:
                    desired[serial_lead] = lead_cur
                moved_one = blk
                park_c = home.get(blk)
                if park_c is not None:
                    escape_goal[blk] = park_c
                    escape_ttl[blk] = 300
                for n in names:
                    if n not in (serial_lead, blk):
                        desired[n] = pose[n][:2]
                if now % 100 == 0:
                    print(
                        f"[greed_coop] {tag} shove t={now} "
                        f"who={blk} to={pick_step} done={done}/{total}",
                        flush=True,
                    )
                return True

            # Endgame: never stay in hole-hold forever — clear ttl and push.
            if _endgame_active() and serial_ticks_since_unload >= 120:
                serial_retreat_ttl = 0
            # Endgame: if path[0] free, always advance lead alone.
            if (
                _endgame_active()
                and path
                and occ.get(path[0]) in (None, serial_lead)
            ):
                for n in names:
                    desired[n] = pose[n][:2]
                desired[serial_lead] = path[0]
                wait_pri[serial_lead] = (
                    float(wait_pri.get(serial_lead, 0.0)) + 8000.0
                )
                moved_one = serial_lead
                serial_retreat_ttl = 0
            # Endgame unstick: drive occupied path[0] blocker off corridor.
            elif _endgame_active() and path and (
                serial_stuck_ticks >= 24
                or serial_ticks_since_unload >= 200
            ):
                blk = occ.get(path[0])
                if blk is not None and blk != serial_lead:
                    _serial_shove_blocker(blk, tag="endgame")
            # Mid throat (Cluster A): same shove for idle on path[0].
            # Do not require moved_one is None — drain/tube already "moves"
            # the blocker in place without clearing the throat (11515).
            elif (
                _mid_serial_throat_ok()
                and _env_flag_on("GREED_MID_CORRIDOR_SHOVE", True)
                and path
                and (
                    serial_stuck_ticks >= 24
                    or serial_ticks_since_unload >= 160
                )
            ):
                blk = occ.get(path[0])
                if (
                    blk is not None
                    and blk != serial_lead
                    and blk not in carrying
                ):
                    _serial_shove_blocker(blk, tag="mid-corridor")
            # Endgame serial deadlock → release to parallel RRSC.
            if (
                serial_mode
                and _endgame_active()
                and serial_ticks_since_unload >= 400
                and int(done) < int(total)
            ):
                print(
                    f"[greed_coop] serial-mode OFF (endgame-unstuck) t={now} "
                    f"done={done}/{total} since={serial_ticks_since_unload}",
                    flush=True,
                )
                serial_endgame_ban_until = int(now) + 800
                _exit_serial_fleet(cool=400)
                serial_skip_apply = True
            if serial_mode and now % 500 == 0:
                _occ_pad = occ.get(lead_goal)
                _occ_nxt = occ.get(path[0]) if path else None
                _occ_st = occ.get(_lstation) if _lstation else None
                print(
                    f"[greed_coop] serial-dbg lead={serial_lead} "
                    f"pos={lead_cur} goal={lead_goal} path={len(path)} "
                    f"stuck={serial_stuck_ticks} "
                    f"since_unload={serial_ticks_since_unload} "
                    f"ttl={serial_retreat_ttl} moved={moved_one} "
                    f"on_pad={int(on_pad)} "
                    f"pad_who={_occ_pad} nxt_who={_occ_nxt} "
                    f"st={_lstation} st_who={_occ_st} "
                    f"pads={_lpads} dest={_ltask.get('destination')} "
                    f"carry={serial_lead in carrying} "
                    f"n_carry={len(carrying)} done={done}/{total}",
                    flush=True,
                )
            # Tube squat: idle agents on pad/station freeze single-file forever.
            # Stay in serial and shove (OFF↔ON thrash was killing 10594/11608).
            # Mid dense: also clear idle on path[:4] (Cluster A path[0] freeze).
            if (
                serial_mode
                and serial_ticks_since_unload >= 100
                and now % 50 == 0
            ):
                squat_cells: List[Cell] = []
                if lead_goal is not None:
                    squat_cells.append(lead_goal)
                if _lstation is not None:
                    squat_cells.append(_lstation)
                if (
                    _mid_serial_throat_ok()
                    and _env_flag_on("GREED_MID_TUBE_PATH", True)
                    and path
                ):
                    squat_cells.extend(path[:4])
                squatters = []
                seen_sq: Set[str] = set()
                for cell in squat_cells:
                    who = occ.get(cell)
                    if (
                        who is not None
                        and who != serial_lead
                        and who not in carrying
                        and who not in seen_sq
                    ):
                        squatters.append(who)
                        seen_sq.add(who)
                if squatters:
                    lead_cur_now = pose[serial_lead][:2]
                    lead_advancing = (
                        desired.get(serial_lead, lead_cur_now) != lead_cur_now
                        and occ.get(lead_goal) in (None, serial_lead)
                    )
                    # Don't fight lead's free-pad advance this tick.
                    if lead_advancing:
                        squatters = []
                    for who in squatters:
                        park_c = home.get(who)
                        if park_c is not None:
                            escape_goal[who] = park_c
                            escape_ttl[who] = 200
                        force_stay.discard(who)
                        face_commit.pop(who, None)
                        cur = pose[who][:2]
                        nxt = None
                        if park_c is not None:
                            step = _bfs_path_cells(
                                cur, park_c, move_blocked
                            )
                            if step and occ.get(step[0]) in (None, who):
                                nxt = step[0]
                        if nxt is None:
                            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                                cand = (cur[0] + dx, cur[1] + dy)
                                if cand in move_blocked:
                                    continue
                                ow = occ.get(cand)
                                if ow in (None, who):
                                    nxt = cand
                                    break
                                # Lead yields its cell so squatter can step out.
                                if ow == serial_lead and cand == lead_cur_now:
                                    for lx, ly in (
                                        (1, 0),
                                        (-1, 0),
                                        (0, 1),
                                        (0, -1),
                                    ):
                                        lc = (
                                            lead_cur_now[0] + lx,
                                            lead_cur_now[1] + ly,
                                        )
                                        if lc in move_blocked or lc == cur:
                                            continue
                                        if occ.get(lc) not in (
                                            None,
                                            serial_lead,
                                        ):
                                            continue
                                        desired[serial_lead] = lc
                                        wait_pri[serial_lead] = max(
                                            float(
                                                wait_pri.get(serial_lead, 0.0)
                                            ),
                                            float(wait_pri.get(who, 0.0))
                                            + 100.0,
                                        )
                                        nxt = cand
                                        break
                                if nxt is not None:
                                    break
                        if nxt is not None:
                            desired[who] = nxt
                            wait_pri[who] = (
                                float(wait_pri.get(who, 0.0)) + 8000.0
                            )
                    if (
                        serial_ticks_since_unload >= 400
                        and not _endgame_active()
                    ):
                        # Mid sealed tube: resetting since_unload made 11515
                        # loop shove→clear forever. Prefer corridor shove and
                        # keep lead; only soft-reset stuck counters.
                        # P0-A: extreme pack + long since → escalate OFF once
                        # (11260/12755 mid-hold forever).
                        _far_rim = _lead_on_far_rim()
                        # P2: pack below mid-fuse floor but early rim/tube hostage.
                        _early_rim = _early_rim_pred(
                            since=3000,
                            far_rim=_far_rim,
                            has_squatters=bool(squatters),
                        )
                        # rem>10 closes gap with soft endgame rem<=10 (19951).
                        _pack_esc = _mid_pack_esc_pred(
                            since_hi=800, since_lo=1500, rem_min=10
                        )
                        if _early_rim:
                            _apply_early_rim_hostage(tag="tube-squat")
                        elif _pack_esc:
                            _apply_mid_pack_off(tag="mid-pack-escalate")
                        elif _mid_serial_throat_ok():
                            # Geometry owns path0; tube-squat only evacuates.
                            serial_stuck_ticks = 0
                            serial_retreat_ttl = 0
                            _evacuate_blockers(ttl=120)
                            print(
                                f"[greed_coop] serial tube-squat mid-hold "
                                f"t={now} who={squatters} "
                                f"done={done}/{total}",
                                flush=True,
                            )
                        else:
                            # Still stuck: evacuate + re-elect lead, stay serial.
                            _evacuate_blockers(ttl=120)
                            serial_lead = None
                            serial_ticks_since_unload = 0
                            serial_stuck_ticks = 0
                            serial_last_cell = None
                            serial_retreat_ttl = 0
                            serial_drain_from.clear()
                            print(
                                f"[greed_coop] serial tube-squat clear t={now} "
                                f"who={squatters} done={done}/{total}",
                                flush=True,
                            )
                    elif not _endgame_active():
                        print(
                            f"[greed_coop] serial tube-squat shove t={now} "
                            f"who={squatters} done={done}/{total}",
                            flush=True,
                        )
            # P0-A/P2: extreme-pack mid freeze without relying on squatters.
            # rem>8 covers 10613 rem-gap (was rem>15 missed rem=11).
            if (
                now % 100 == 0
                and not serial_skip_apply
                and _mid_pack_esc_pred(
                    since_hi=2000,
                    since_lo=2000,
                    rem_min=8,
                    pack_hi=120,
                    pack_lo=999,  # disable lo-arm for watchdog
                )
            ):
                _apply_mid_pack_off(tag="mid-pack-watchdog")

            # P2 watchdog: early low-pack rim hostage without squatters.
            if (
                now % 100 == 0
                and not serial_skip_apply
                and serial_lead is not None
                and _early_rim_pred(since=3000, require_rim=True)
            ):
                _apply_early_rim_hostage(tag="rim-watchdog")

            # Mid: peel non-lead carriers off keep_path (Cluster B).
            if (
                _mid_serial_throat_ok()
                and _env_flag_on("GREED_MID_PARK_CARRIERS", True)
                and len(carrying) >= 2
                and serial_ticks_since_unload >= 120
                and now % 30 == 0
                and path
                and not serial_skip_apply
            ):
                for agv in list(carrying.keys()):
                    if agv == serial_lead:
                        continue
                    cell = pose[agv][:2]
                    if cell not in keep_path and (
                        not path or _manh(cell, path[0]) > 1
                    ):
                        continue
                    own_pads = set(
                        unload_pads(
                            str(
                                (carrying.get(agv) or {}).get("destination")
                                or ""
                            )
                        )
                    )
                    if cell in own_pads:
                        continue
                    opts: List[Cell] = []
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        cand = (cell[0] + dx, cell[1] + dy)
                        if (
                            cand in move_blocked
                            or cand in keep_path
                            or cand == lead_goal
                            or (
                                _lstation is not None and cand == _lstation
                            )
                            or not (
                                1 <= cand[0] <= 20 and 1 <= cand[1] <= 20
                            )
                        ):
                            continue
                        if occ.get(cand) is None:
                            opts.append(cand)
                    if opts:
                        pick = max(
                            opts, key=lambda c: (_manh(c, lead_goal), c)
                        )
                        force_stay.discard(agv)
                        face_commit.pop(agv, None)
                        desired[agv] = pick
                        wait_pri[agv] = (
                            float(wait_pri.get(agv, 0.0)) + 9000.0
                        )
                        # Don't steal lead's free advance this tick.
                        if path and occ.get(path[0]) in (None, serial_lead):
                            pass
                        elif moved_one is None:
                            moved_one = agv
                    dest_c = None
                    if own_pads:
                        dest_c = min(
                            own_pads, key=lambda c: (_manh(cell, c), c)
                        )
                    if dest_c is None:
                        dest_c = home.get(agv)
                    if dest_c is not None:
                        escape_goal[agv] = dest_c
                        escape_ttl[agv] = 200

            # Mid: hard-park non-lead same-dest carriers (19439 / helped 15543).
            if (
                _mid_serial_throat_ok()
                and _env_flag_on("GREED_MID_SAME_DEST_PARK", True)
                and len(carrying) >= 2
                and int(n_blocked_interior) >= 150
                and max(0, int(total) - int(done)) > 15
                and serial_ticks_since_unload >= 160
                and now % 40 == 0
                and not serial_skip_apply
            ):
                _lead_dest = str(
                    (carrying.get(serial_lead) or {}).get("destination") or ""
                )
                if _lead_dest:
                    for agv in list(carrying.keys()):
                        if agv == serial_lead:
                            continue
                        if (
                            str(
                                (carrying.get(agv) or {}).get("destination")
                                or ""
                            )
                            != _lead_dest
                        ):
                            continue
                        park_c = home.get(agv)
                        if park_c is None:
                            continue
                        cell = pose[agv][:2]
                        force_stay.discard(agv)
                        face_commit.pop(agv, None)
                        escape_goal[agv] = park_c
                        escape_ttl[agv] = max(
                            int(escape_ttl.get(agv, 0)), 320
                        )
                        if path and (
                            cell in keep_path or _manh(cell, path[0]) <= 1
                        ):
                            for dx, dy in (
                                (1, 0),
                                (-1, 0),
                                (0, 1),
                                (0, -1),
                            ):
                                cand = (cell[0] + dx, cell[1] + dy)
                                if (
                                    cand in move_blocked
                                    or cand in keep_path
                                    or cand == lead_goal
                                    or not (
                                        1 <= cand[0] <= 20
                                        and 1 <= cand[1] <= 20
                                    )
                                ):
                                    continue
                                if occ.get(cand) is None:
                                    desired[agv] = cand
                                    wait_pri[agv] = (
                                        float(wait_pri.get(agv, 0.0)) + 9500.0
                                    )
                                    break

            # Sticky/early ineffective: force rotate (v12 P2: no far-rim gate;
            # early no-sticky fallback when fuse_hits high). Cap ≤3.
            _sticky_active_rot = (
                int(mid_serial_sticky_done) >= 0
                and int(done) == int(mid_serial_sticky_done)
            )
            _early_rot_ok = (
                bool(is_synth)
                and bool(dense_maze)
                and int(done) < 40
                and int(mid_pack_fuse_hits) >= 3
                and serial_ticks_since_unload >= 1200
                and _env_flag_on("GREED_EARLY_FORCE_ROTATE", True)
            )
            _sticky_force_rot = (
                serial_mode
                and (_sticky_active_rot or _early_rot_ok)
                and _env_flag_on("GREED_STICKY_FORCE_ROTATE", True)
                and serial_ticks_since_unload >= 800
                and len(carrying) > 1
                and now % 200 == 0
                and serial_lead is not None
                and mid_sticky_force_rot_n < 3
            )
            if _sticky_force_rot:
                _blk = occ.get(path[0]) if path else None
                if (
                    (_blk is not None and _blk != serial_lead)
                    or serial_ticks_since_unload >= 1000
                ):
                    if _blk is not None and _blk != serial_lead:
                        park_c = home.get(_blk)
                        if park_c is not None:
                            escape_goal[_blk] = park_c
                            escape_ttl[_blk] = max(
                                int(escape_ttl.get(_blk, 0)), 800
                            )
                        force_stay.discard(_blk)
                        face_commit.pop(_blk, None)
                        _clear_path0_blocker(_blk, tag="sticky-rim")
                    _rot_before = int(mid_sticky_force_rot_n)
                    _new = _sticky_force_rotate_pick(tag="in-serial")
                    if _new is not None:
                        serial_lead = _new
                        serial_stuck_ticks = 0
                        serial_last_cell = None
                        serial_retreat_ttl = 0
                        serial_drain_from.clear()
                        serial_ticks_since_unload = 0
                        serial_rotate_cool_until = int(now) + 1200
                        # Exhausted rotates → column evacuate + ban.
                        if (
                            int(mid_sticky_force_rot_n) >= 3
                            and int(_rot_before) < 3
                        ):
                            _lc2 = pose.get(serial_lead, (0, 0, 0))[:2]
                            _occ2 = {pose[n][:2]: n for n in names}
                            for n2, cell2 in list(_occ2.items()):
                                if n2 == serial_lead:
                                    continue
                                if cell2[0] != _lc2[0]:
                                    continue
                                park_c = home.get(n2)
                                if park_c is None:
                                    continue
                                escape_goal[n2] = park_c
                                escape_ttl[n2] = max(
                                    int(escape_ttl.get(n2, 0)), 800
                                )
                                force_stay.discard(n2)
                                face_commit.pop(n2, None)
                            _evacuate_blockers(ttl=200)
                            mid_serial_ban_until = int(now) + 5000
                            mid_sticky_force_rot_n = 0
                            serial_skip_leads.clear()
                            _exit_serial_fleet(cool=5000)
                            serial_skip_apply = True
                            print(
                                f"[greed_coop] sticky-rotate-exhaust t={now} "
                                f"ban=5000 up={mid_sticky_upgrade_n} "
                                f"done={done}/{total}",
                                flush=True,
                            )

            # Starve rotate with cooldown — avoid thrashing two same-dest carriers.
            if (
                serial_mode
                and serial_ticks_since_unload >= 240
                and len(carrying) > 1
                and now % 120 == 0
                and int(now) >= int(serial_rotate_cool_until)
            ):
                _ck = _sticky_lead_key

                alts = [
                    n
                    for n in carrying
                    if n != serial_lead and n not in serial_skip_leads
                ]
                if not alts:
                    alts = [n for n in carrying if n != serial_lead]
                if (
                    _mid_serial_throat_ok()
                    and _env_flag_on("GREED_MID_SAME_DEST_PARK", True)
                    and int(n_blocked_interior) >= 150
                    and max(0, int(total) - int(done)) > 15
                    and serial_lead is not None
                ):
                    _ld = str(
                        (carrying.get(serial_lead) or {}).get("destination")
                        or ""
                    )
                    if _ld:
                        _diff = [
                            n
                            for n in alts
                            if str(
                                (carrying.get(n) or {}).get("destination")
                                or ""
                            )
                            != _ld
                        ]
                        alts = _diff if _diff else []
                old_lead = serial_lead
                new_lead = min(alts, key=_ck) if alts else serial_lead
                if new_lead != serial_lead:
                    serial_lead = new_lead
                    serial_stuck_ticks = 0
                    serial_last_cell = None
                    serial_retreat_ttl = 0
                    serial_drain_from.clear()
                    serial_rotate_cool_until = int(now) + 400
                    print(
                        f"[greed_coop] serial-lead rotate t={now} "
                        f"lead={serial_lead} since_unload="
                        f"{serial_ticks_since_unload} done={done}/{total}",
                        flush=True,
                    )
                    # Mid: peel old lead off corridor so rotate is not a no-op.
                    # Do not reuse _serial_shove_blocker — it would freeze the
                    # new lead at the pre-rotate lead_cur.
                    if (
                        _mid_serial_throat_ok()
                        and _env_flag_on("GREED_MID_ROTATE_PEEL", True)
                        and old_lead is not None
                        and old_lead in carrying
                        and old_lead != serial_lead
                    ):
                        ocell = pose[old_lead][:2]
                        if ocell in keep_path or (
                            path and _manh(ocell, path[0]) <= 1
                        ):
                            ropts: List[Cell] = []
                            for dx, dy in (
                                (1, 0),
                                (-1, 0),
                                (0, 1),
                                (0, -1),
                            ):
                                cand = (ocell[0] + dx, ocell[1] + dy)
                                if (
                                    cand in move_blocked
                                    or cand in keep_path
                                    or cand == lead_goal
                                    or occ.get(cand) is not None
                                    or not (
                                        1 <= cand[0] <= 20
                                        and 1 <= cand[1] <= 20
                                    )
                                ):
                                    continue
                                ropts.append(cand)
                            if ropts:
                                pick = max(
                                    ropts,
                                    key=lambda c: (_manh(c, lead_goal), c),
                                )
                                force_stay.discard(old_lead)
                                face_commit.pop(old_lead, None)
                                desired[old_lead] = pick
                                wait_pri[old_lead] = (
                                    float(wait_pri.get(old_lead, 0.0))
                                    + 9000.0
                                )
                            park_c = home.get(old_lead)
                            if park_c is not None:
                                escape_goal[old_lead] = park_c
                                escape_ttl[old_lead] = 200
                            if now % 100 == 0:
                                print(
                                    f"[greed_coop] mid-rotate peel t={now} "
                                    f"who={old_lead} done={done}/{total}",
                                    flush=True,
                                )
            last_yielders = set()
            for n in names:
                blocked_streak[n] = 0
            serial_skip_apply = False
            return desired
        return None
    finally:
        ctx.serial_mode = serial_mode
        ctx.serial_lead = serial_lead
        ctx.serial_skip_apply = serial_skip_apply
        ctx.serial_retreat_ttl = serial_retreat_ttl
        ctx.serial_stuck_ticks = serial_stuck_ticks
        ctx.serial_last_cell = serial_last_cell
        ctx.serial_ticks_since_unload = serial_ticks_since_unload
        ctx.serial_rotate_cool_until = serial_rotate_cool_until
        ctx.serial_reenter_cool_until = serial_reenter_cool_until
        ctx.serial_endgame_ban_until = serial_endgame_ban_until
        ctx.base_fleet_busy = base_fleet_busy
        ctx.max_fleet_busy = max_fleet_busy
        ctx._pre_serial_fleet = _pre_serial_fleet
        ctx.blocked = blocked
        ctx.mid_pack_futile_n = mid_pack_futile_n
        ctx.mid_pack_done_at_off = mid_pack_done_at_off
        ctx.mid_serial_ban_until = mid_serial_ban_until
        ctx.mid_pack_fuse_hits = mid_pack_fuse_hits
        ctx.mid_serial_sticky_done = mid_serial_sticky_done
        ctx.mid_sticky_upgrade_n = mid_sticky_upgrade_n
        ctx.mid_sticky_force_rot_n = mid_sticky_force_rot_n
        ctx.swap_retreat_n = swap_retreat_n
        ctx.path0_block_who = path0_block_who
        ctx.path0_block_ticks = path0_block_ticks
        ctx.mono_lane_evac_n = mono_lane_evac_n
        ctx.deadend_unpack_n = deadend_unpack_n
        ctx.last_task_fallback_n = last_task_fallback_n
        ctx.last_task_hold_t0 = last_task_hold_t0
        ctx.last_task_hold_best_manh = last_task_hold_best_manh
        ctx.n_rrsc_ticks = n_rrsc_ticks
        ctx.claim_freeze_until = claim_freeze_until
        ctx.goals = goals
        ctx.meet_pri = meet_pri
        ctx.stall = stall
