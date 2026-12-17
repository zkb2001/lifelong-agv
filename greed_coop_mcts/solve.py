"""Lifelong warehouse MAPD — default stack: Meeting-RH / RRSC + StageNet + FACN-K.

Shell (shared with classical MAPD validators):
  - FIFO surface heads; one approacher per pickup station
  - pickup / unload dwell; turns cost one tick; no same-tick move+turn

Default policy ``rrsc``: road-rights → StageNet meetings → priority-greedy ticks,
geometry-gated protocols, FACN concurrency K, and legal serial recovery.
Optional policies (``glocal`` / ``rules`` / ``xfmr`` / ``mcts``) stay available
but are lazy-imported so they do not load on the default path.
"""
from __future__ import annotations

import csv
import json
import os
import random
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTHONHASHSEED", "0")

import numpy as np

try:
    import torch as _torch

    _torch.set_num_threads(1)
except Exception:  # noqa: BLE001
    pass

from greed_coop_mcts.motion import (
    bfs_dist_field,
    pitch_for_step,
    turn_aware_next,
    turn_aware_search,
    turn_pitch_chain,
)
from greed_coop_mcts.obs import apply_action
from greed_coop_mcts.paths import RESULTS, TRAJ as TRAJ_DIR

OUT = RESULTS
TRAJ = TRAJ_DIR
from greed_coop_mcts.livelock_ai import LivelockDetector, plan_unblock
from greed_coop_mcts.scenario import (
    TRAJ_HEADER,
    load_scenario,
    load_slot_meta,
    patch_extra_obstacles,
)
from greed_coop_mcts.glocal_rh import (
    PathCommit,
    RHStats,
    advance_commits_after_move,
    commits_to_desired,
    plan_committed,
    sketches_from_commits,
    staging_goals,
    window_repair,
)
from greed_coop_mcts.local_agent import pick_yield_pocket, plan_all_local
from greed_coop_mcts.region_admit import (
    apply_region_admit,
    claim_region_ok,
    count_free_by_region,
    fleet_hard_cap_default,
    occupancy_from_goals,
    region_caps,
)
from greed_coop_mcts.global_altruism import (
    AltruismState,
    apply_focal_altruism,
    focal_gap_ok,
    should_pgfa,
)
from greed_coop_mcts.meeting_rh import (
    MEET_H,
    MEET_W,
    MeetingStats,
    adaptive_meet_w,
    apply_idle_corridor_clear,
    collect_busy_path,
    follow_contract_step,
    idle_clear_goal,
    legalize_desired,
    local_gap_yield,
    run_meeting,
    should_idle_corridor_clear,
    should_meet,
)
from greed_coop_mcts.pgcp import (
    ProgressState,
    apply_idle_hygiene,
    apply_pad_egress,
    cell_degree,
    e4_sticky_enabled,
    effective_fleet_cap,
    rewrite_contested_destinations,
    trigger_progress_response,
    update_progress,
)
from greed_coop_mcts.rule_obs import seal_ghost_border
from greed_coop_mcts.rule_system import RealtimeRuleSystem
from greed_coop_mcts.stage_net import (
    KIND_CLEAR,
    KIND_FINAL,
    StageChoice,
    StageSelector,
    region_id,
)
from greed_coop_mcts.stage_protocol import (
    CommStats,
    IntentSketch,
    StageContract,
    StageRole,
    arbitrate_intents,
)
from greed_coop_mcts.teacher import greedy_action
from greed_coop_mcts.traffic_rules import (
    TempTask,
    assign_temp_tasks,
    learn_traffic_maps,
)
from greed_coop_mcts.validate import format_validation_summary, validate_trajectory

from greed_coop_mcts.grid_util import (
    Cell,
    Pose,
    _HUB13,
    _HUB13_PADS,
    env_flag_on,
    pickup_approach as _pickup_approach,
    neighbors4 as _neighbors4,
    manh as _manh,
    bfs_path_cells as _bfs_path_cells,
    restrict_hub13 as _restrict_hub13,
)
from greed_coop_mcts.solve_ctx import SolveCtx
from greed_coop_mcts import mapd_shell
from greed_coop_mcts import serial_geometry
from greed_coop_mcts.serial_geometry import maybe_serial_desired
from greed_coop_mcts import recovery as recovery_mod

_NET_CACHE: Dict[str, Any] = {}


def _get_net(device: str):
    """Legacy CostTracer loader — MCTS policy removed from paper stack."""
    del device
    return None


def _need_mcts(pos: Dict[str, Cell], active: List[str], radius: int = 3) -> bool:
    cells = [pos[n] for n in active]
    for i, a in enumerate(cells):
        for b in cells[i + 1 :]:
            if _manh(a, b) <= radius:
                return True
    return False


def _adaptive_greed_coop(
    stall: int,
    greed_w: float,
    coop_w: float,
    yield_w: float,
) -> Tuple[float, float, float]:
    """Shift toward greed under prolonged stall to break yield livelock."""
    if stall < 80:
        return greed_w, coop_w, yield_w
    if stall < 200:
        # Mild: less yielding, slightly more greed.
        return (
            min(0.85, greed_w + 0.15),
            max(0.10, coop_w - 0.10),
            max(0.0, yield_w - 0.05),
        )
    # Hard stall: almost pure personal progress + conflict hard-stop only.
    return (
        min(0.90, greed_w + 0.30),
        max(0.08, coop_w - 0.20),
        0.0,
    )


def _mats_desired(
    *,
    names: List[str],
    pose: Dict[str, Pose],
    goals: Dict[str, Cell],
    blocked: Set[Cell],
    force_stay: Set[str],
    net: Any,
    num_simulations: int,
    k_proximal: int,
    device: str,
    seed: int,
    greed_w: float = 0.55,
    coop_w: float = 0.35,
    yield_w: float = 0.10,
    force_mcts: bool = False,
) -> Dict[str, Cell]:
    """Removed experimental MCTS policy (paper stack is RRSC-only)."""
    raise RuntimeError(
        "policy=mcts / neural MCTS path removed; use policy=rrsc (paper default)"
    )
    pos = {n: pose[n][:2] for n in names}
    desired: Dict[str, Cell] = {}
    active = [n for n in names if n not in force_stay]
    agents = [
        LocalAgent(name=n, pos=pos[n], goal=goals.get(n)) for n in active
    ]

    acts: Dict[str, str] = {}
    if agents and (force_mcts or _need_mcts(pos, active)):
        ordered = pick_ego_crowded(agents)
        planner = NeuralLocalMCTS(
            net=net,
            cfg=MCTSConfig(
                num_simulations=int(num_simulations),
                horizon=4,
                k_proximal=int(k_proximal),
                greed_w=float(greed_w),
                coop_w=float(coop_w),
                yield_w=float(yield_w),
                seed=int(seed) % 997,
            ),
            device=device,
        )
        acts = planner.plan(ordered, list(blocked))

    for n in names:
        if n in force_stay:
            desired[n] = pos[n]
            continue
        others = [pos[m] for m in names if m != n]
        if n in acts:
            desired[n] = apply_action(pos[n], acts[n], blocked)
        else:
            ga = greedy_action(pos[n], goals.get(n), others, blocked)
            desired[n] = apply_action(pos[n], ga, blocked)
    return desired


def solve(
    slot: int,
    *,
    meta: Optional[dict] = None,
    task_csv: Optional[Path] = None,
    max_sim_time: int = 200000,
    wall_timeout: float = 1800.0,
    progress_every: int = 500,
    num_simulations: int = 24,
    k_proximal: int = 3,
    greed_w: float = 0.55,
    coop_w: float = 0.35,
    yield_w: float = 0.10,
    use_traffic_rules: bool = True,
    policy: str = "rrsc",  # rrsc | auto | glocal | rules | xfmr | mcts
    use_stage_net: bool = False,
    force_stage_net: bool = False,
    use_rule_net: bool = False,
    use_cgpn: bool = False,
    use_facn: bool = True,
    use_serial: bool = True,
    use_pgcp: bool = True,
    use_pgfa: bool = True,
    use_corridor_skill: bool = False,
    use_ai_assign: bool = True,
    use_assign_rl: bool = False,
    assign_rl_explore: bool = False,
    assign_rl_ckpt: str = "",
    assign_policy: Optional[object] = None,
    midgame_policy: Optional[object] = None,
    force_fleet_cap: Optional[int] = None,
    device: str = "cpu",
    lifelong_random: bool = False,
    lifelong_seed: int = 0,
    lifelong_batch: int = 24,
    lifelong_low_water: int = 8,
    lifelong_max_total: Optional[int] = None,
    result_tag: str = "",
    downgrade: str = "",
) -> dict:
    t0 = time.perf_counter()
    # Downgrade switches: GREED_DOWNGRADE=facn,serial and/or --downgrade / kwargs.
    from greed_coop_mcts.ablation_switches import (
        apply_downgrade,
        downgrade_tag,
        env_downgrade,
        parse_downgrade,
    )

    _req_off = env_downgrade() | parse_downgrade(downgrade)
    from greed_coop_mcts.task_assign import resolve_ai_assign

    use_ai_assign = resolve_ai_assign(bool(use_ai_assign))
    # Assign-RL is FROZEN non-default (on-policy collapsed: timeout ↑). Opt-in only
    # via GREED_ASSIGN_RL=1 + ckpt. Prefer rule D-TP/DAD + assign_rank residual.
    _arl_env = str(os.environ.get("GREED_ASSIGN_RL", "")).strip().lower()
    if _arl_env in ("1", "true", "yes", "on"):
        use_assign_rl = True
    else:
        # Explicit off / unset → never enable free-explore assign RL by default.
        use_assign_rl = False
    _exp_env = str(os.environ.get("GREED_ASSIGN_EXPLORE", "")).strip().lower()
    if _exp_env in ("1", "true", "yes", "on"):
        assign_rl_explore = True
    ckpt_env = str(os.environ.get("GREED_ASSIGN_CKPT", "") or "").strip()
    if ckpt_env:
        assign_rl_ckpt = ckpt_env
    runtime_assign_policy = assign_policy
    # ModeNet: episode-level PureCtrl regime (active dual path; AB abandoned).
    _mode_id = None
    _mode_src = ""
    try:
        from greed_coop_mcts.mode_net import (
            apply_regime,
            mode_ctrl_enabled,
            resolve_mode_id,
        )

        if mode_ctrl_enabled():
            _meta_m = meta
            if _meta_m is None:
                try:
                    from greed_coop_mcts.synth_maps.generate import load_synth_meta

                    _meta_m = load_synth_meta(int(slot))
                except Exception:  # noqa: BLE001
                    _meta_m = {"n_agvs": 12}
            _mode_id, _mode_src = resolve_mode_id(dict(_meta_m or {}))
            apply_regime(int(_mode_id))
            os.environ.setdefault("GREED_PURE_CTRL", "1")
            os.environ.setdefault("GREED_ASSIGN_PURE", "1")
            os.environ.pop("GREED_ASSIGN_AB", None)
            print(
                f"[greed_coop] mode_ctrl id={_mode_id} src={_mode_src}",
                flush=True,
            )
    except Exception as _mode_exc:  # noqa: BLE001
        print(f"[greed_coop] mode_ctrl skipped: {_mode_exc}", flush=True)

    _ab = str(os.environ.get("GREED_ASSIGN_AB", "")).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if runtime_assign_policy is None and _ab:
        from greed_coop_mcts.ab_ctrl_policy import make_ab_policy

        os.environ["GREED_ASSIGN_RANK"] = "0"
        _ckpt = str(os.environ.get("GREED_ASSIGN_CKPT", "") or "").strip()
        _exp = str(os.environ.get("GREED_ASSIGN_EXPLORE", "")).strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        runtime_assign_policy = make_ab_policy(
            ckpt=_ckpt or None,
            device=device,
            explore=bool(_exp or assign_rl_explore),
            record=bool(_exp or assign_rl_explore),
            temperature=float(os.environ.get("GREED_ASSIGN_TEMP", "1.0") or 1.0),
        )
        use_ai_assign = True
        use_assign_rl = False
    _pure = str(os.environ.get("GREED_ASSIGN_PURE", "")).strip().lower()
    if runtime_assign_policy is None and _pure in ("1", "true", "yes", "on"):
        from greed_coop_mcts.fleet_assign_net import (
            FLEET_CKPT,
            FLEET_CKPT_V0,
            FLEET_CKPT_V2,
            FLEET_CKPT_V3,
            FLEET_CKPT_V3_BEST,
            FLEET_CKPT_V3_GATES,
            FleetAssignPolicy,
            load_fleet_policy,
            make_fleet_net,
        )

        # Pure mode: no rule assign_rank residual; meet boost off by default.
        os.environ["GREED_ASSIGN_RANK"] = "0"
        os.environ.setdefault("GREED_PURE_MEET", "0")
        _ckpt = str(os.environ.get("GREED_ASSIGN_CKPT", "") or "").strip()
        if _ckpt:
            _path = Path(_ckpt)
        elif FLEET_CKPT_V3_BEST.is_file():
            _path = FLEET_CKPT_V3_BEST
        elif FLEET_CKPT_V3_GATES.is_file():
            _path = FLEET_CKPT_V3_GATES
        elif FLEET_CKPT_V3.is_file():
            _path = FLEET_CKPT_V3
        elif FLEET_CKPT_V2.is_file():
            _path = FLEET_CKPT_V2
        elif FLEET_CKPT.is_file():
            _path = FLEET_CKPT
        else:
            _path = FLEET_CKPT_V0
        _net = load_fleet_policy(_path, device=device)
        if _net is None:
            _arch = str(os.environ.get("GREED_FLEET_ARCH", "v3") or "v3")
            _net = make_fleet_net(_arch)
        _exp = str(os.environ.get("GREED_ASSIGN_EXPLORE", "")).strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        runtime_assign_policy = FleetAssignPolicy(
            _net,
            device=device,
            explore=bool(_exp or assign_rl_explore),
            record=bool(_exp or assign_rl_explore),
            temperature=float(os.environ.get("GREED_ASSIGN_TEMP", "1.0") or 1.0),
        )
        use_ai_assign = True
        use_assign_rl = False
    _orc = str(os.environ.get("GREED_ASSIGN_ORACLE", "")).strip().lower()
    if runtime_assign_policy is None and _orc in ("1", "true", "yes", "on"):
        from greed_coop_mcts.sla_oracle import SLAOraclePolicy

        runtime_assign_policy = SLAOraclePolicy()
        use_ai_assign = True
        use_assign_rl = False
    if runtime_assign_policy is None and bool(use_assign_rl):
        from greed_coop_mcts.assign_net import (
            ASSIGN_IL_CKPT,
            AssignPolicy,
            load_assign_policy,
        )

        _path = Path(assign_rl_ckpt) if assign_rl_ckpt else ASSIGN_IL_CKPT
        _net = load_assign_policy(_path, device=device)
        if _net is not None:
            try:
                _blend = float(os.environ.get("GREED_ASSIGN_RULE_BLEND", "0") or 0)
            except ValueError:
                _blend = 0.0
            runtime_assign_policy = AssignPolicy(
                _net,
                device=device,
                explore=False,
                rule_blend=float(_blend),
            )
            use_ai_assign = True
        else:
            runtime_assign_policy = None
            use_assign_rl = False
    if runtime_assign_policy is not None:
        use_ai_assign = True
    _flags = apply_downgrade(
        use_facn=use_facn,
        use_serial=use_serial,
        use_stage_net=use_stage_net,
        use_pgcp=use_pgcp,
        use_pgfa=use_pgfa,
        use_corridor_skill=use_corridor_skill,
        extra=downgrade,
    )
    use_facn = bool(_flags["use_facn"])
    use_serial = bool(_flags["use_serial"])
    use_stage_net = bool(_flags["use_stage_net"])
    use_pgcp = bool(_flags["use_pgcp"])
    use_pgfa = bool(_flags["use_pgfa"])
    use_corridor_skill = bool(_flags["use_corridor_skill"])
    # Also treat explicit False kwargs as downgrades for result_tag.
    if not use_facn:
        _req_off.add("facn")
    if not use_serial:
        _req_off.add("serial")
    # StageNet is off-by-default (teacher staging only); only tag if explicitly
    # listed in GREED_DOWNGRADE / --downgrade.
    if "stagenet" in (env_downgrade() | parse_downgrade(downgrade)):
        _req_off.add("stagenet")
    # Pure AI control stack (SerialNet + force StageNet). Opt-in via GREED_PURE_CTRL.
    pure_ctrl = None
    serial_record: list = []
    _serial_rec_on = str(os.environ.get("GREED_SERIAL_RECORD", "")).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    try:
        from greed_coop_mcts.pure_ctrl_bundle import PureCtrlBundle, pure_ctrl_enabled

        if pure_ctrl_enabled():
            pure_ctrl = PureCtrlBundle.maybe_load(device=device)
            if pure_ctrl is not None and pure_ctrl.force_stage:
                force_stage_net = True
                use_stage_net = True
    except Exception as _pc_exc:  # noqa: BLE001
        print(f"[greed_coop] pure_ctrl load skipped: {_pc_exc}", flush=True)
        pure_ctrl = None
    # Midgame v4: joint Stage+endpoint (+wait_k) inside run_meeting.
    midgame_pol = midgame_policy
    if midgame_pol is not None:
        if hasattr(midgame_pol, "reset_rollout"):
            midgame_pol.reset_rollout()
        print(
            f"[greed_coop] midgame v4 StageHorizon injected "
            f"explore={bool(getattr(midgame_pol, 'explore', False))} "
            f"record={bool(getattr(midgame_pol, 'record', False))}",
            flush=True,
        )
    else:
        try:
            from greed_coop_mcts.midgame_net import (
                MIDGAME_CKPT,
                make_midgame_policy,
                midgame_enabled,
            )

            if midgame_enabled():
                _mexp = str(os.environ.get("GREED_MIDGAME_EXPLORE", "")).strip().lower() in (
                    "1",
                    "true",
                    "yes",
                    "on",
                )
                _mrec = str(os.environ.get("GREED_MIDGAME_RECORD", "")).strip().lower() in (
                    "1",
                    "true",
                    "yes",
                    "on",
                )
                _ckpt_env = str(os.environ.get("GREED_MIDGAME_CKPT", "") or "").strip()
                _has_ckpt = bool(
                    (_ckpt_env and Path(_ckpt_env).is_file()) or MIDGAME_CKPT.is_file()
                )
                if _has_ckpt or _mexp or _mrec:
                    midgame_pol = make_midgame_policy(
                        device=device,
                        explore=bool(_mexp),
                        record=bool(_mexp or _mrec),
                    )
                    if hasattr(midgame_pol, "reset_rollout"):
                        midgame_pol.reset_rollout()
                    print(
                        f"[greed_coop] midgame v4 StageHorizon "
                        f"explore={_mexp} record={_mexp or _mrec}",
                        flush=True,
                    )
                else:
                    print(
                        "[greed_coop] midgame skipped: no ckpt (train midgame_v4_stage)",
                        flush=True,
                    )
        except Exception as _mg_exc:  # noqa: BLE001
            print(f"[greed_coop] midgame load skipped: {_mg_exc}", flush=True)
            midgame_pol = None
    if not use_pgcp:
        _req_off.add("pgcp")
    if not use_pgfa:
        _req_off.add("pgfa")
    if not result_tag and _req_off:
        result_tag = downgrade_tag(_req_off)
    if meta is None:
        meta = load_slot_meta(
            int(slot),
            max_sim_time=int(max_sim_time),
            wall_timeout=float(wall_timeout),
            n_tasks=100,
        )
        assert meta, f"missing meta for slot {slot}"
    meta = dict(meta)
    sid = str(meta.get("id") or f"SH{int(slot):02d}_gcm")
    meta["id"] = sid

    tcsv = Path(task_csv) if task_csv else Path(meta["task_csv"])
    meta["task_csv"] = str(tcsv.resolve())
    mod, env, agv_states, task_states, _ = load_scenario(
        tcsv, Path(meta["position_csv"]), force_reload=True
    )
    del mod, task_states
    if meta.get("extra_obstacles"):
        patch_extra_obstacles(env, list(meta["extra_obstacles"]))

    static_list = list(env.get_static_obstacles() or [])
    static_all = {(int(p[0]), int(p[1])) for p in static_list}

    pickups: Dict[str, Cell] = {}
    dropoffs: Dict[str, Cell] = {}
    jpath = Path(meta.get("map_json") or "")
    if jpath.is_file():
        j = json.loads(jpath.read_text(encoding="utf-8"))
        for p in j.get("pickups") or []:
            pickups[str(p["name"])] = (int(p["x"]), int(p["y"]))
        for p in j.get("dropoffs") or []:
            dropoffs[str(p["name"])] = (int(p["x"]), int(p["y"]))

    stations = set(pickups.values()) | set(dropoffs.values())
    walls = set(static_all) - set(stations)
    # Seal ghost border x=0/y=0: planner tensors use GRID=21 (coords 0..20) but
    # the competition validator only accepts [1,20]. Training already seals this;
    # runtime must too or RRSC/local will path along the illegal rim.
    # Soft + hard motion: walls AND station centers (pickup + dropoff).
    # Rule: station landmarks are never traversable; pickup uses approach
    # door, unload uses the pad ring around the dropoff center.
    blocked = seal_ghost_border(set(walls) | set(stations))
    move_blocked = seal_ghost_border(set(walls) | set(stations))
    free = {
        (x, y)
        for x in range(1, 21)
        for y in range(1, 21)
        if (x, y) not in blocked
    }
    dist_cache: Dict[Cell, Dict[Cell, int]] = {}

    def _field(goal: Cell) -> Dict[Cell, int]:
        if goal not in dist_cache:
            dist_cache[goal] = bfs_dist_field(goal, blocked)
        return dist_cache[goal]

    def _spath(a: Cell, b: Cell, *, pitch: Optional[int] = None) -> int:
        """Path length in ticks; with pitch, includes turn costs."""
        if pitch is not None:
            cost, _, _ = turn_aware_search(a, b, blocked, int(pitch))
            if cost < 1e17:
                return int(round(cost))
        field = _field(b)
        if a in field:
            return int(field[a])
        return 10_000 + _manh(a, b)

    def _bfs_next(
        cur: Cell,
        goal: Cell,
        *,
        reserved: Set[Cell],
        pitch: int,
    ) -> Cell:
        """Obstacle-aware one-step; edge cost = turn_ticks + 1 move."""
        if cur == goal:
            return cur
        # Always respect station no-step (pickup/dropoff centers).
        return turn_aware_next(
            cur,
            goal,
            blocked,
            int(pitch),
            reserved=reserved,
        )

    def unload_pads(dest_name: str) -> List[Cell]:
        center = dropoffs.get(str(dest_name))
        if not center:
            return []
        pads = [
            c
            for c in _neighbors4(center)
            if 1 <= c[0] <= 20
            and 1 <= c[1] <= 20
            and c not in blocked
        ]
        return _restrict_hub13(dest_name, pads)

    from greed_coop_mcts.urgent_tasks import UrgentSLATracker, parse_remaining_time

    urgent_sla = UrgentSLATracker()
    queues: Dict[str, List[dict]] = defaultdict(list)
    with tcsv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            st = str(row.get("start_point") or "").strip()
            tid_s = str(row.get("task_id") or "").strip()
            dest_s = str(row.get("end_point") or "").strip()
            if not st or not tid_s:
                continue
            rt = parse_remaining_time(row.get("remaining_time"))
            task_row = {
                "task_id": tid_s,
                "start_point": st,
                "destination": dest_s,
                "end_point": dest_s,
                "priority": row.get("priority") or "Normal",
                "remaining_time": rt,
            }
            queues[st].append(task_row)
            urgent_sla.register(task_row, release_t=0)
    total = sum(len(v) for v in queues.values())
    initial_total = int(total)
    station_names = sorted(pickups.keys()) or sorted(queues.keys())
    dest_names = sorted(dropoffs.keys())
    if not dest_names:
        dest_names = sorted(
            {
                str(t.get("destination") or t.get("end_point") or "")
                for qq in queues.values()
                for t in qq
                if str(t.get("destination") or t.get("end_point") or "")
            }
        )
    life_rng = random.Random(int(lifelong_seed) if lifelong_seed else int(slot) * 10007 + 3)
    life_counters: Dict[str, int] = {}
    for st, qq in queues.items():
        for t in qq:
            tid0 = str(t.get("task_id") or "")
            if "-" in tid0 and tid0.rsplit("-", 1)[-1].isdigit():
                pref, num = tid0.rsplit("-", 1)
                life_counters[pref] = max(int(life_counters.get(pref, 0)), int(num))
    n_streamed = 0
    stream_on = False

    def _queue_pending() -> int:
        return sum(len(v) for v in queues.values())

    def _inflight() -> int:
        return len(assigned) + len(carrying)

    def _spawn_random_task() -> dict:
        st = life_rng.choice(station_names)
        dest_s = life_rng.choice(dest_names)
        life_counters[st] = int(life_counters.get(st, 0)) + 1
        urgent = life_rng.random() < 0.12
        return {
            "task_id": f"{st}-{life_counters[st]}",
            "start_point": st,
            "destination": dest_s,
            "end_point": dest_s,
            "priority": "Urgent" if urgent else "Normal",
            "remaining_time": (
                int(120 + life_rng.randint(0, 280)) if urgent else None
            ),
        }

    def _maybe_refill_lifelong() -> None:
        nonlocal total, n_streamed, stream_on
        if not lifelong_random:
            return
        if not station_names or not dest_names:
            return
        if done >= initial_total and not stream_on:
            stream_on = True
        if not stream_on:
            return
        if lifelong_max_total is not None and total >= int(lifelong_max_total):
            return
        if _queue_pending() + _inflight() >= int(lifelong_low_water):
            return
        batch = max(1, int(lifelong_batch))
        if lifelong_max_total is not None:
            batch = min(batch, max(0, int(lifelong_max_total) - int(total)))
        for _ in range(batch):
            task = _spawn_random_task()
            queues[str(task["start_point"])].append(task)
            urgent_sla.register(task, release_t=int(now))
            total += 1
            n_streamed += 1

    pose: Dict[str, Pose] = {}
    home: Dict[str, Cell] = {}
    for name, agv in agv_states.items():
        st = agv["state"] if isinstance(agv, dict) else agv.state
        pose[name] = (int(st[0]), int(st[1]), int(st[3]) if len(st) > 3 else 90)
        home[name] = (int(st[0]), int(st[1]))
    names = sorted(pose)

    assigned: Dict[str, dict] = {}
    carrying: Dict[str, dict] = {}
    loaded: Dict[str, bool] = {n: False for n in names}
    dest: Dict[str, str] = {n: "" for n in names}
    tid: Dict[str, str] = {n: "" for n in names}
    wait_pri: Dict[str, float] = {n: 0.0 for n in names}
    approach_station: Dict[str, str] = {}
    force_stay: Set[str] = set()
    escape_goal: Dict[str, Cell] = {}
    escape_ttl: Dict[str, int] = {}
    face_commit: Dict[str, Tuple[int, int]] = {}

    steps: Dict[str, List[dict]] = {n: [] for n in names}
    now = 0
    done = 0
    done_seen: Set[str] = set()
    rule_sys: Optional[RealtimeRuleSystem] = None
    xfmr = None
    # RRSC is the default. RuleNet is opt-in (goal-flow teacher otherwise).
    use_rrsc = policy in ("rrsc", "auto")
    use_glocal = policy == "glocal"
    if policy in ("auto", "rrsc", "rules", "glocal"):
        if use_rule_net:
            from greed_coop_mcts.rule_net import RULE_CKPT

            if not RULE_CKPT.exists():
                if policy in ("rrsc", "rules", "glocal"):
                    raise RuntimeError(
                        "use_rule_net but checkpoint missing; "
                        "run: python -m greed_coop_mcts.train_rule_system"
                    )
                rule_sys = RealtimeRuleSystem(device=device, use_net=False)
            else:
                rule_sys = RealtimeRuleSystem(device=device, use_net=True)
        else:
            rule_sys = RealtimeRuleSystem(device=device, use_net=False)
    if policy == "rules":
        use_glocal = False
        use_rrsc = False
    if policy == "glocal":
        use_rrsc = False
    if policy == "rrsc":
        use_glocal = False
        # Deterministic StageNet / numpy paths for reproducible meetings.
        np.random.seed(0)
        try:
            import torch

            torch.manual_seed(0)
            torch.use_deterministic_algorithms(False)
        except Exception:  # noqa: BLE001
            pass
    if use_rrsc and rule_sys is None:
        use_rrsc = False
    if policy in ("auto", "xfmr", "mcts"):
        raise RuntimeError(
            f"policy={policy!r} removed from paper stack; use policy=rrsc "
            "(or rules/glocal)"
        )
    if policy == "xfmr" and xfmr is None:
        raise RuntimeError("policy=xfmr removed from paper stack")
    use_rules = (
        (not use_glocal)
        and (not use_rrsc)
        and rule_sys is not None
        and policy != "mcts"
        and policy != "xfmr"
    )
    use_xfmr = (
        (not use_rules)
        and (not use_glocal)
        and (not use_rrsc)
        and xfmr is not None
        and policy != "mcts"
    )
    # RRSC never uses CostTracer; skip load so ckpt I/O cannot perturb RNG.
    net = None if use_rrsc else _get_net(device)
    n_mcts_calls = 0
    n_xfmr_calls = 0
    n_rule_ticks = 0
    n_glocal_ticks = 0
    n_rrsc_ticks = 0
    glocal_stats = CommStats()
    blocked_streak: Dict[str, int] = defaultdict(int)
    restage_cool: Dict[str, int] = defaultdict(int)
    last_yielders: Set[str] = set()
    # Always build when requested: even if RRSC ignores temp-tasks, the scan
    # advances RNG and must stay for bit-stable SH/SYN parity.
    traffic = learn_traffic_maps(meta) if use_traffic_rules else None
    n_temp_overrides = 0
    temp_counts: Dict[str, int] = defaultdict(int)
    sticky_winners: Dict[str, str] = {}
    # Capacity-anchored ceiling + Throat-Band + Adaptive Stage Authority.
    asa_stage_net = bool(use_stage_net)
    near_pad_deg2 = 0
    if use_rrsc or use_glocal or use_rules:
        from greed_coop_mcts.pgcp import (
            adaptive_use_stage_net,
            near_pad_deg2_count,
            throat_band_fleet_cap,
        )

        near_pad_deg2 = int(
            near_pad_deg2_count(blocked, set(dropoffs.values()))
        )
        max_fleet_busy = throat_band_fleet_cap(
            len(names), near_pad_deg2, base=6
        )
        if use_rrsc and use_stage_net and not force_stage_net:
            asa_stage_net = bool(
                adaptive_use_stage_net(len(names), near_pad_deg2)
            )
        if force_stage_net and use_stage_net:
            asa_stage_net = True
    else:
        max_fleet_busy = 3 if use_traffic_rules else 8
    path_commits: Dict[str, PathCommit] = {}
    rh_stats = RHStats()
    RH_HORIZON = 8
    stage_sel: Optional[StageSelector] = None
    meet_stats = MeetingStats()
    meet_contracts: Dict[str, StageContract] = {}
    meet_pri: Dict[str, float] = {}
    last_meet_t = -1
    claim_freeze_until = -1  # pulsed clear window after stall-drop
    last_stall_drop_t = -10_000
    # A3: soft unlock released=0 streak → hand to serial geometry.
    unlock_rel0_streak = 0
    geom_handoff_until = -1
    # GREED_LIVELOCK_MODE: full | detect | plan | off
    #   full   = early AI detect + path-guided unblock (default)
    #   detect = early AI detect, but legacy evacuate
    #   plan   = stall=300 soft timing, but path-guided unblock
    #   off    = legacy soft unlock only (ablation baseline)
    livelock_mode = str(os.environ.get("GREED_LIVELOCK_MODE", "full")).strip().lower()
    if livelock_mode not in ("full", "detect", "plan", "off"):
        livelock_mode = "full"
    # SH17-class: small fleet + extreme near-pad labyrinth.
    # Default unlock (AI@~40 + soft@300 + claim_freeze~80) thrash-deadlocks
    # after ~60 done. Use rare soft-only unlock with short freeze instead.
    # SH03 (near≈74) keeps the normal unlock stack.
    # Extreme packing (synth-hard obs≳150): SH17 soft-only still starves —
    # keep AI detect + aggressive evacuate instead of unlock_gated.
    n_blocked_interior = sum(
        1
        for c in blocked
        if 1 <= int(c[0]) <= 20 and 1 <= int(c[1]) <= 20
    )
    # extreme_pack: ultra-dense (affects flood/unlock_gated). Keep ≥150 so
    # SH17 (pack≈119) retains soft-only unlock.
    # serial_pack / dense_maze: SYN VI often sits at pack∈[90,109] / near<75
    # and previously never entered recovery — widen gates on synth only; SH
    # keeps the stricter thresholds that already pass SH01–40.
    extreme_pack = int(n_blocked_interior) >= 150
    is_synth = bool(
        str(sid).upper().startswith("SYN") or int(slot) >= 10000
    )
    if is_synth:
        serial_pack = int(n_blocked_interior) >= 100
        dense_maze = bool(
            serial_pack
            or (
                int(near_pad_deg2) >= 55
                and int(n_blocked_interior) >= 90
            )
            or (
                len(names) >= 14
                and int(near_pad_deg2) >= 50
                and int(n_blocked_interior) >= 80
            )
        )
    else:
        serial_pack = int(n_blocked_interior) >= 110
        dense_maze = bool(
            serial_pack
            or (
                int(near_pad_deg2) >= 75
                and int(n_blocked_interior) >= 100
            )
        )
    _dm_env = str(os.environ.get("GREED_DENSE_MAZE", "")).strip().lower()
    if _dm_env in ("0", "off", "false", "no"):
        dense_maze = False
        extreme_pack = False
        serial_pack = False
    elif _dm_env in ("1", "on", "true", "yes"):
        dense_maze = True
        serial_pack = True
    # Station centers stay non-traversable on all maps (incl. dense SYN).
    unlock_gated = (
        (not lifelong_random)
        and len(names) <= 9
        and int(near_pad_deg2) >= 100
        and (not extreme_pack)
    )
    if unlock_gated and livelock_mode != "off":
        livelock_mode = "off"  # soft-only; no early AI detect
    livelock_det = LivelockDetector(
        window=48, score_th=0.70, min_freeze_ticks=36, cooldown=90
    )
    unlock_no_prog = 0
    last_unlock_done = -1
    print(
        f"[greed_coop] livelock_mode={livelock_mode}"
        f" unlock_gated={int(unlock_gated)}"
        f" dense_maze={int(dense_maze)} pack={int(n_blocked_interior)}"
        f" near_pad_deg2={int(near_pad_deg2)} n={len(names)}",
        flush=True,
    )
    clear_cool: Dict[str, int] = defaultdict(int)
    yield_cool: Dict[str, int] = defaultdict(int)
    endgame_lead: Optional[str] = None
    endgame_lead_goal: Optional[Cell] = None
    altruism = AltruismState()
    progress = ProgressState()
    last_unload_pad: Dict[str, Cell] = {}
    base_fleet_busy = int(max_fleet_busy)
    if force_fleet_cap is not None:
        base_fleet_busy = int(force_fleet_cap)
        max_fleet_busy = int(force_fleet_cap)
    recent_commit_h = float(MEET_W)
    if use_rrsc:
        stage_sel = StageSelector(
            device=device,
            use_net=bool(asa_stage_net),
            use_cgpn=bool(use_cgpn),
        )
    region_free = count_free_by_region(blocked)
    region_cap = region_caps(region_free)
    sum_parallel_busy = 0
    n_parallel_samples = 0
    sum_region_occ = 0.0
    n_stage_admit_demote = 0
    # Phase B: dense/serial_pack throttle concurrency before throat jam.
    # Keep modest (3) so early throughput survives; serial still forces K=1.
    # Mid-pack SYN (70–99) gets a milder cap to cut late-tube jams.
    if serial_pack or dense_maze:
        _pack_k_cap = 3
    elif is_synth and int(n_blocked_interior) >= 70:
        _pack_k_cap = 4
    else:
        _pack_k_cap = None
    # Optional override: raise/lower concurrency ceiling (joint FACN PPO).
    _pack_env = str(os.environ.get("GREED_PACK_K_CAP", "") or "").strip()
    if _pack_env:
        try:
            _pack_k_cap = max(2, int(_pack_env))
        except ValueError:
            pass
    # Stall→serial threshold: SYN recovers earlier (old VI cluster was 80–89).
    _stall_serial_th = 600 if is_synth else 900
    # FACN: learned concurrency Δ on top of TBC (oracle override disables).
    # Adaptive FACN Authority: raise-eligible open fleets, or mild n≥16
    # fleets (near-pad corridors ≤ THROTTLE_NEAR_HI). Flood maps stay TBC.
    facn = None
    n_free_cells = len(free)
    if (
        force_fleet_cap is None
        and bool(use_facn)
        and (use_rrsc or use_glocal or use_rules)
    ):
        from greed_coop_mcts.facn_net import FacnController, afa_allow_attach

        facn_eligible = bool(
            afa_allow_attach(
                n_agents=len(names),
                free=n_free_cells,
                near_pad_deg2=int(near_pad_deg2),
                k_tbc=int(max_fleet_busy),
            )
        )
        if facn_eligible:
            facn = FacnController.maybe_load(
                device=device,
                enabled=True,
                k_tbc=int(max_fleet_busy),
                n_agents=len(names),
                free=n_free_cells,
                near_pad_deg2=int(near_pad_deg2),
                n_pickups=len(pickups),
                n_dropoffs=len(dropoffs),
                region_free=list(region_free.values()),
                slot=int(slot) if slot is not None else None,
            )
            base_fleet_busy = int(facn.current_k(remaining=int(total)))
            if _pack_k_cap is not None:
                base_fleet_busy = min(int(base_fleet_busy), int(_pack_k_cap))
    corridor_ctrl = None
    n_corridor_apply = 0
    del use_corridor_skill  # experimental corridor skill removed
    use_corridor_skill = False
    done_at_facn = 0
    serial_mode = False
    serial_lead: Optional[str] = None
    serial_stuck_ticks = 0
    serial_skip_apply = False
    serial_last_cell: Optional[Cell] = None
    serial_ticks_since_unload = 0
    serial_hold: Set[str] = set()
    serial_evacuees: Set[str] = set()
    # After lead retreats, hold the hole so blockers can step in (no reclaim).
    serial_retreat_ttl = 0
    serial_drain_from: Dict[str, Cell] = {}
    serial_rotate_cool_until = 0
    # After serial OFF, block immediate re-enter (prevents thrash).
    serial_reenter_cool_until = 0
    # After endgame serial deadlocks, ban soft/hard endgame re-enter awhile
    # so parallel RRSC can finish (10079 Bumblebee↔Smokescreen @97).
    serial_endgame_ban_until = 0
    n_serial_ai_allow = 0
    n_serial_ai_veto = 0
    n_serial_ai_force = 0
    # rem<=1 LAST_TASK_HOLD: track age so ghost advance can fall back to
    # endgame-unstuck. Age resets only on Manh-to-pad improvement — cell
    # ±1 oscillation used to keep age≈1 forever (9/10 late-99 VI).
    last_task_hold_t0 = 0
    last_task_hold_best_manh = 99
    # Extreme-pack mid escalate/watchdog thrash (15543/16620/19951): after
    # several OFF without done↑, ban re-entering mid serial for a while.
    mid_pack_futile_n = 0
    mid_pack_done_at_off = -1
    mid_serial_ban_until = 0
    # Late-mid sticky fuse hits (19439); micro-progress (Δdone≤3) keeps hits.
    mid_pack_fuse_hits = 0
    mid_serial_sticky_done = -1
    # Sticky ineffective (16620/19790): second pass upgrade counter.
    mid_sticky_upgrade_n = 0
    mid_sticky_force_rot_n = 0
    # path[0] blocker dwell → one-shot swap-retreat (v12 P1).
    path0_block_who: Optional[str] = None
    path0_block_ticks = 0
    swap_retreat_n = 0
    # Q5 mono-lane: one carrier in 1-wide corridor (16491/18812/19347).
    mono_lane_evac_n = 0
    # Q6 dead-end dropoff tube unpack (16491/18812).
    deadend_unpack_n = 0
    # rem=1 last-task fallback thrash (14228): after N fallbacks skip lead.
    last_task_fallback_n = 0
    serial_skip_leads: set = set()
    _pre_serial_fleet = int(base_fleet_busy)
    last_progress_wall = time.perf_counter()

    ctx = SolveCtx()
    ctx.use_ai_assign = bool(use_ai_assign)
    ctx.n_ai_assign = 0
    ctx.n_urgent_steal = 0
    ctx.n_dad_defer = 0
    ctx.assign_policy = runtime_assign_policy
    # Offline ranking residual + PACE externality (rule cost only; no free RL).
    ctx.assign_residual_fn = None
    ctx.pace_fn = None
    try:
        from greed_coop_mcts.assign_rank import resolve_rank_policy

        _rank = resolve_rank_policy(device=device)
        if _rank is not None:
            ctx.assign_residual_fn = _rank.as_fn()
    except Exception:  # noqa: BLE001
        ctx.assign_residual_fn = None
    try:
        from greed_coop_mcts.pace_net import resolve_pace_policy

        _pace = resolve_pace_policy(device=device)
        if _pace is not None:
            ctx.pace_fn = _pace.as_fn()
    except Exception:  # noqa: BLE001
        ctx.pace_fn = None
    if runtime_assign_policy is not None and hasattr(
        runtime_assign_policy, "reset_rollout"
    ):
        runtime_assign_policy.reset_rollout()

    def _sync_ctx() -> None:
        ctx.names = names
        ctx.pose = pose
        ctx.carrying = carrying
        ctx.assigned = assigned
        ctx.force_stay = force_stay
        ctx.face_commit = face_commit
        ctx.escape_goal = escape_goal
        ctx.escape_ttl = escape_ttl
        ctx.wait_pri = wait_pri
        ctx.home = home
        ctx.pickups = pickups
        ctx.dropoffs = dropoffs
        ctx.queues = queues
        ctx.approach_station = approach_station
        ctx.loaded = loaded
        ctx.dest = dest
        ctx.tid = tid
        ctx.done_seen = done_seen
        ctx.last_unload_pad = last_unload_pad
        ctx.urgent_sla = urgent_sla
        ctx.free = free
        ctx.move_blocked = move_blocked
        ctx.blocked = blocked
        ctx.dist_cache = dist_cache
        ctx.total = total
        ctx.done = done
        ctx.now = now
        ctx.stall = stall
        ctx.is_synth = is_synth
        ctx.dense_maze = dense_maze
        ctx.serial_pack = serial_pack
        ctx.unlock_gated = unlock_gated
        ctx.extreme_pack = extreme_pack
        ctx.lifelong_random = lifelong_random
        ctx.n_blocked_interior = n_blocked_interior
        ctx.facn = facn
        ctx._pack_k_cap = _pack_k_cap
        ctx.use_serial = bool(use_serial)
        ctx.serial_mode = serial_mode if use_serial else False
        ctx.serial_lead = serial_lead if use_serial else None
        ctx.serial_stuck_ticks = serial_stuck_ticks
        ctx.serial_skip_apply = serial_skip_apply
        ctx.serial_last_cell = serial_last_cell
        ctx.serial_ticks_since_unload = serial_ticks_since_unload
        ctx.serial_retreat_ttl = serial_retreat_ttl
        ctx.serial_drain_from = serial_drain_from
        ctx.serial_rotate_cool_until = serial_rotate_cool_until
        ctx.serial_reenter_cool_until = serial_reenter_cool_until
        ctx.serial_endgame_ban_until = serial_endgame_ban_until
        ctx.last_task_hold_t0 = last_task_hold_t0
        ctx.last_task_hold_best_manh = last_task_hold_best_manh
        ctx.mid_pack_futile_n = mid_pack_futile_n
        ctx.mid_pack_done_at_off = mid_pack_done_at_off
        ctx.mid_serial_ban_until = mid_serial_ban_until
        ctx.mid_pack_fuse_hits = mid_pack_fuse_hits
        ctx.mid_serial_sticky_done = mid_serial_sticky_done
        ctx.mid_sticky_upgrade_n = mid_sticky_upgrade_n
        ctx.mid_sticky_force_rot_n = mid_sticky_force_rot_n
        ctx.path0_block_who = path0_block_who
        ctx.path0_block_ticks = path0_block_ticks
        ctx.swap_retreat_n = swap_retreat_n
        ctx.mono_lane_evac_n = mono_lane_evac_n
        ctx.deadend_unpack_n = deadend_unpack_n
        ctx.last_task_fallback_n = last_task_fallback_n
        ctx.serial_skip_leads = serial_skip_leads
        ctx._pre_serial_fleet = _pre_serial_fleet
        ctx.last_progress_wall = last_progress_wall
        ctx.base_fleet_busy = base_fleet_busy
        ctx.max_fleet_busy = max_fleet_busy
        ctx.claim_freeze_until = claim_freeze_until
        ctx.geom_handoff_until = geom_handoff_until
        ctx.unlock_no_prog = unlock_no_prog
        ctx.last_unlock_done = last_unlock_done
        ctx.unlock_rel0_streak = unlock_rel0_streak
        ctx.last_stall_drop_t = last_stall_drop_t
        ctx.stream_on = stream_on
        ctx.n_rrsc_ticks = n_rrsc_ticks
        ctx.progress = progress
        ctx.sticky_winners = sticky_winners
        ctx.livelock_det = livelock_det
        ctx.livelock_mode = livelock_mode
        ctx.use_rrsc = use_rrsc
        ctx.use_rules = use_rules
        ctx.use_glocal = use_glocal
        ctx.use_ecbs = False
        ctx.use_ai_assign = bool(use_ai_assign)
        ctx.n_ai_assign = int(getattr(ctx, "n_ai_assign", 0) or 0)
        ctx.assign_policy = runtime_assign_policy
        ctx.rule_sys = rule_sys
        ctx.stage_sel = stage_sel
        ctx.blocked_streak = blocked_streak
        ctx.last_yielders = last_yielders
        ctx._stall_serial_th = _stall_serial_th
        ctx.steps = steps
        ctx.unload_pads = unload_pads
        ctx._spath = _spath
        ctx._field = _field
        ctx._bfs_next = _bfs_next
        ctx._last_cell = _last_cell
        ctx._last_pitch = _last_pitch
        ctx._queue_pending = _queue_pending
        ctx.evacuate_blockers = (
            lambda *, ttl=48: mapd_shell.evacuate_blockers(ctx, ttl=ttl)
        )
        ctx.release_approachers = lambda: mapd_shell.release_approachers(ctx)
        ctx.goals_and_priority = lambda: mapd_shell.goals_and_priority(ctx)
        ctx.endgame_hold = lambda: serial_geometry.endgame_hold(ctx)
        ctx.endgame_active = lambda: serial_geometry.endgame_active(ctx)
        ctx.force_nav_walls_only = (
            lambda: serial_geometry.force_nav_walls_only(ctx)
        )
        ctx.enter_serial_fleet = (
            lambda: serial_geometry.enter_serial_fleet(ctx)
        )
        ctx.exit_serial_fleet = (
            lambda *, cool=300: serial_geometry.exit_serial_fleet(ctx, cool=cool)
        )
        ctx.serial_reenter_blocked = (
            lambda: serial_geometry.serial_reenter_blocked(ctx)
        )
        ctx.mid_serial_enter_blocked = (
            lambda: serial_geometry.mid_serial_enter_blocked(ctx)
        )
        ctx.apply_mid_pack_off = (
            lambda *, tag: serial_geometry.apply_mid_pack_off(ctx, tag=tag)
        )
        ctx.lead_on_far_rim = (
            lambda lead_cell=None: serial_geometry.lead_on_far_rim(ctx, lead_cell)
        )
        ctx.early_rim_pred = (
            lambda **kw: serial_geometry.early_rim_pred(ctx, **kw)
        )
        ctx.mid_pack_esc_pred = (
            lambda **kw: serial_geometry.mid_pack_esc_pred(ctx, **kw)
        )
        ctx.apply_early_rim_hostage = (
            lambda *, tag: serial_geometry.apply_early_rim_hostage(ctx, tag=tag)
        )
        ctx.mid_serial_throat_ok = (
            lambda: serial_geometry.mid_serial_throat_ok(ctx)
        )
        ctx.sticky_lead_key = (
            lambda n: serial_geometry.sticky_lead_key(ctx, n)
        )
        ctx.sticky_force_rotate_pick = (
            lambda *, tag: serial_geometry.sticky_force_rotate_pick(ctx, tag=tag)
        )

    def _load_ctx() -> None:
        nonlocal blocked, base_fleet_busy, max_fleet_busy, _pre_serial_fleet
        nonlocal serial_mode, serial_lead, serial_retreat_ttl, serial_stuck_ticks
        nonlocal serial_last_cell, serial_ticks_since_unload, serial_rotate_cool_until
        nonlocal serial_reenter_cool_until, serial_endgame_ban_until
        nonlocal last_task_hold_t0, last_task_hold_best_manh, serial_skip_apply
        nonlocal mid_pack_futile_n, mid_pack_done_at_off, mid_serial_ban_until
        nonlocal mid_pack_fuse_hits, mid_serial_sticky_done, mid_sticky_upgrade_n
        nonlocal mid_sticky_force_rot_n, swap_retreat_n, path0_block_who
        nonlocal path0_block_ticks, mono_lane_evac_n, deadend_unpack_n
        nonlocal last_task_fallback_n, done, now, stall, claim_freeze_until
        nonlocal geom_handoff_until, unlock_no_prog, last_unlock_done
        nonlocal unlock_rel0_streak, last_stall_drop_t, stream_on, n_rrsc_ticks
        nonlocal last_progress_wall
        blocked = ctx.blocked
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
        serial_endgame_ban_until = ctx.serial_endgame_ban_until
        last_task_hold_t0 = ctx.last_task_hold_t0
        last_task_hold_best_manh = ctx.last_task_hold_best_manh
        serial_skip_apply = ctx.serial_skip_apply
        mid_pack_futile_n = ctx.mid_pack_futile_n
        mid_pack_done_at_off = ctx.mid_pack_done_at_off
        mid_serial_ban_until = ctx.mid_serial_ban_until
        mid_pack_fuse_hits = ctx.mid_pack_fuse_hits
        mid_serial_sticky_done = ctx.mid_serial_sticky_done
        mid_sticky_upgrade_n = ctx.mid_sticky_upgrade_n
        mid_sticky_force_rot_n = ctx.mid_sticky_force_rot_n
        swap_retreat_n = ctx.swap_retreat_n
        path0_block_who = ctx.path0_block_who
        path0_block_ticks = ctx.path0_block_ticks
        mono_lane_evac_n = ctx.mono_lane_evac_n
        deadend_unpack_n = ctx.deadend_unpack_n
        last_task_fallback_n = ctx.last_task_fallback_n
        done = ctx.done
        now = ctx.now
        stall = ctx.stall
        claim_freeze_until = ctx.claim_freeze_until
        geom_handoff_until = ctx.geom_handoff_until
        unlock_no_prog = ctx.unlock_no_prog
        last_unlock_done = ctx.last_unlock_done
        unlock_rel0_streak = ctx.unlock_rel0_streak
        last_stall_drop_t = ctx.last_stall_drop_t
        stream_on = ctx.stream_on
        n_rrsc_ticks = ctx.n_rrsc_ticks
        last_progress_wall = ctx.last_progress_wall

    def _force_nav_walls_only():
        _sync_ctx(); serial_geometry.force_nav_walls_only(ctx); _load_ctx()

    def _enter_serial_fleet():
        _sync_ctx(); serial_geometry.enter_serial_fleet(ctx); _load_ctx()

    def _exit_serial_fleet(*, cool: int = 300):
        _sync_ctx(); serial_geometry.exit_serial_fleet(ctx, cool=cool); _load_ctx()

    def _serial_reenter_blocked():
        _sync_ctx(); r = serial_geometry.serial_reenter_blocked(ctx); _load_ctx(); return r

    def _mid_serial_enter_blocked():
        _sync_ctx(); r = serial_geometry.mid_serial_enter_blocked(ctx); _load_ctx(); return r

    def _apply_mid_pack_off(*, tag: str):
        _sync_ctx(); serial_geometry.apply_mid_pack_off(ctx, tag=tag); _load_ctx()

    def _lead_on_far_rim(lead_cell=None):
        _sync_ctx(); r = serial_geometry.lead_on_far_rim(ctx, lead_cell); _load_ctx(); return r

    def _early_rim_pred(**kw):
        _sync_ctx(); r = serial_geometry.early_rim_pred(ctx, **kw); _load_ctx(); return r

    def _mid_pack_esc_pred(**kw):
        _sync_ctx(); r = serial_geometry.mid_pack_esc_pred(ctx, **kw); _load_ctx(); return r

    def _apply_early_rim_hostage(*, tag: str):
        _sync_ctx(); serial_geometry.apply_early_rim_hostage(ctx, tag=tag); _load_ctx()

    def _endgame_active():
        _sync_ctx(); r = serial_geometry.endgame_active(ctx); _load_ctx(); return r

    def _endgame_hold():
        _sync_ctx(); r = serial_geometry.endgame_hold(ctx); _load_ctx(); return r

    def _build_ctrl_obs() -> "np.ndarray":
        from greed_coop_mcts.fleet_ctrl_obs import build_ctrl_obs
        from greed_coop_mcts.urgent_tasks import is_urgent

        tot = max(1, int(total))
        wall_left = max(
            0.0, 1.0 - (time.perf_counter() - t0) / max(1e-3, float(wall_timeout))
        )
        try:
            u_pend = sum(
                1 for qq in queues.values() for t in qq if is_urgent(t)
            )
            u_fly = sum(
                1
                for bag in (carrying, assigned)
                for t in bag.values()
                if is_urgent(t)
            )
        except Exception:  # noqa: BLE001
            u_pend = 0
            u_fly = 0
        busy = len(carrying) + len(assigned)
        return build_ctrl_obs(
            done=int(done),
            total=int(tot),
            n_urgent_pending=int(u_pend),
            n_urgent_inflight=int(u_fly),
            n_carry=len(carrying),
            n_approach=len(assigned),
            n_agents=len(names),
            stall=int(stall),
            wall_frac_left=float(wall_left),
            near_pad_deg2=int(near_pad_deg2),
            dense_maze=bool(dense_maze),
            busy_ratio=float(busy) / float(max(1, len(names))),
            k_cur=int(base_fleet_busy),
            k_tbc=int(max_fleet_busy),
            serial_on=bool(serial_mode),
            ticks_since_progress=int(stall),
            claim_hunger=int(getattr(facn, "claim_hunger", 0) or 0) if facn else 0,
        )

    def _serial_ai_allow(reason: str, *, hard_force: bool = False) -> bool:
        """Gate soft serial enters via SerialNet; hard_force always ON."""
        nonlocal n_serial_ai_allow, n_serial_ai_veto, n_serial_ai_force, serial_lead
        obs = None
        if _serial_rec_on or (
            pure_ctrl is not None and getattr(pure_ctrl, "serial_ready", False)
        ):
            try:
                obs = _build_ctrl_obs()
            except Exception:  # noqa: BLE001
                obs = None
        if _serial_rec_on and obs is not None:
            serial_record.append(
                {
                    "obs": obs.tolist(),
                    "label": 1,
                    "reason": str(reason),
                    "t": int(now),
                    "done": int(done),
                    "total": int(total),
                }
            )
        if hard_force:
            n_serial_ai_force += 1
            return True
        if pure_ctrl is None or not getattr(pure_ctrl, "serial_ready", False):
            return True
        if obs is None:
            return True
        want, lead_i = pure_ctrl.serial.decide(
            obs,
            t=int(now),
            n_agents=len(names),
            force_heuristic_on=False,
            heuristic_fire=True,
        )
        if want:
            n_serial_ai_allow += 1
            if 0 <= int(lead_i) < len(names) and serial_lead is None:
                # Prefer AI lead hint only when no lead yet; carriers preferred.
                cand = names[int(lead_i)]
                if cand in carrying or cand in assigned:
                    serial_lead = cand
            return True
        n_serial_ai_veto += 1
        return False

    def _env_flag_on(name: str, default: bool = True) -> bool:
        return env_flag_on(name, default)

    def _mid_serial_throat_ok():
        _sync_ctx(); r = serial_geometry.mid_serial_throat_ok(ctx); _load_ctx(); return r

    def _sticky_lead_key(n: str):
        _sync_ctx(); r = serial_geometry.sticky_lead_key(ctx, n); _load_ctx(); return r

    def _sticky_force_rotate_pick(*, tag: str):
        _sync_ctx(); r = serial_geometry.sticky_force_rotate_pick(ctx, tag=tag); _load_ctx(); return r

    def _claim():
        _sync_ctx(); mapd_shell.claim(ctx); _load_ctx()

    def _goals_and_priority():
        _sync_ctx(); r = mapd_shell.goals_and_priority(ctx); _load_ctx(); return r

    def _assign_escape():
        _sync_ctx(); mapd_shell.assign_escape(ctx); _load_ctx()

    def _try_pickup_rise():
        _sync_ctx(); mapd_shell.try_pickup_rise(ctx); _load_ctx()

    def _try_unload():
        _sync_ctx(); mapd_shell.try_unload(ctx); _load_ctx()

    def _apply_desired(desired):
        _sync_ctx(); r = mapd_shell.apply_desired(ctx, desired); _load_ctx(); return r

    def _release_approachers():
        _sync_ctx(); r = mapd_shell.release_approachers(ctx); _load_ctx(); return r

    def _evacuate_blockers(*, ttl: int = 48):
        _sync_ctx(); r = mapd_shell.evacuate_blockers(ctx, ttl=ttl); _load_ctx(); return r



    mode = (
        "rrsc"
        if use_rrsc
        else (
            "glocal"
            if use_glocal
            else ("rules" if use_rules else ("xfmr" if use_xfmr else "mcts/greedy"))
        )
    )
    print(
        f"[greed_coop] policy={mode} traffic_rules={traffic is not None}"
        + (f" meet_h={MEET_H}" if use_rrsc else "")
        + f" rule_net={bool(use_rule_net and rule_sys is not None and getattr(rule_sys, 'use_net', False))}"
        + f" cgpn={bool(use_cgpn and stage_sel is not None and getattr(stage_sel, 'cgpn', None) is not None)}"
        + f" facn={bool(facn is not None)} k0={int(base_fleet_busy)}"
        + (
            f" d0={int(facn.delta)} neural={bool(facn.net is not None)}"
            if facn is not None
            else ""
        )
        + f" ai_assign={bool(use_ai_assign)}",
        flush=True,
    )

    def _row(n: str, t: int) -> dict:
        x, y, p = pose[n]
        return {
            "timestamp": t,
            "name": n,
            "X": x,
            "Y": y,
            "pitch": int(p) % 360,
            "loaded": "TRUE" if loaded[n] else "FALSE",
            "destination": dest[n] if loaded[n] else "",
            "Emergency": "FALSE",
            "task-id": tid[n] if loaded[n] else "",
        }

    skip_traj = str(os.environ.get("GREED_SKIP_TRAJ", "")).strip().lower() in (
        "1",
        "true",
        "yes",
    )
    # Append-only viz CSV for pygame (contiguous timestamps — no rolling rewrite jumps).
    viz_on = str(os.environ.get("GREED_VIZ_TRAJ", "")).strip().lower() in (
        "1",
        "true",
        "yes",
    )
    try:
        viz_max_mb = max(8, int(os.environ.get("GREED_VIZ_MAX_MB", "80")))
    except ValueError:
        viz_max_mb = 80
    viz_path = TRAJ_DIR / f"{sid}_viz.csv"
    viz_fh = None
    viz_writer: Optional[csv.DictWriter] = None
    viz_last_t = -1
    viz_rows_since_check = 0

    def _close_viz() -> None:
        nonlocal viz_fh, viz_writer
        if viz_fh is not None:
            try:
                viz_fh.flush()
                viz_fh.close()
            except Exception:  # noqa: BLE001
                pass
        viz_fh = None
        viz_writer = None

    def _open_viz(*, fresh: bool) -> None:
        nonlocal viz_fh, viz_writer
        _close_viz()
        viz_path.parent.mkdir(parents=True, exist_ok=True)
        if fresh or not viz_path.is_file():
            viz_fh = viz_path.open("w", newline="", encoding="utf-8")
            viz_writer = csv.DictWriter(viz_fh, fieldnames=TRAJ_HEADER)
            viz_writer.writeheader()
        else:
            viz_fh = viz_path.open("a", newline="", encoding="utf-8")
            viz_writer = csv.DictWriter(viz_fh, fieldnames=TRAJ_HEADER)

    def _flush_viz(force: bool = False) -> None:
        if viz_fh is not None:
            viz_fh.flush()

    def _maybe_compact_viz() -> None:
        """If viz grows huge, keep a trailing contiguous window (rare)."""
        nonlocal viz_rows_since_check, viz_last_t
        if not viz_on or not viz_path.is_file():
            return
        viz_rows_since_check += 1
        if viz_rows_since_check < 2000:
            return
        viz_rows_since_check = 0
        try:
            sz = viz_path.stat().st_size
        except OSError:
            return
        if sz < int(viz_max_mb) * 1024 * 1024:
            return
        _close_viz()
        try:
            with viz_path.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if not rows:
                _open_viz(fresh=True)
                return
            # Keep last ~viz_max_mb/2 worth by time span (~12k ticks @ 8 AGVs ≈ 80MB/5)
            times = sorted({int(r["timestamp"]) for r in rows})
            keep_from = times[max(0, len(times) - 8000)]
            kept = [r for r in rows if int(r["timestamp"]) >= keep_from]
            with viz_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=TRAJ_HEADER)
                w.writeheader()
                for r in kept:
                    w.writerow({k: r.get(k, "") for k in TRAJ_HEADER})
            viz_last_t = int(kept[-1]["timestamp"]) if kept else -1
            print(
                f"[greed_coop] viz compact keep_from={keep_from} "
                f"rows={len(kept)} path={viz_path.name}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[greed_coop] viz compact failed: {exc}", flush=True)
        _open_viz(fresh=False)

    # Online validity (works with GREED_SKIP_TRAJ=1 — never fake VALID).
    # Mirrors full validator motion/collision/dwell essentials.
    _audit_prev_xy: Dict[str, Cell] = {}
    _audit_prev_pitch: Dict[str, int] = {}
    _audit_prev_loaded: Dict[str, bool] = {}
    online_n_collisions = 0
    online_n_swaps = 0
    online_n_illegal_motion = 0
    online_n_hard_wall = 0
    online_n_action_dwell = 0

    def _audit_tick() -> None:
        """MAPD legality: OOB/wall/coll/swap/step/turn/action-dwell."""
        nonlocal online_n_collisions, online_n_swaps
        nonlocal online_n_illegal_motion, online_n_hard_wall
        nonlocal online_n_action_dwell
        cur_xy: Dict[str, Cell] = {}
        cur_pitch: Dict[str, int] = {}
        cur_loaded: Dict[str, bool] = {}
        by_cell: Dict[Cell, List[str]] = {}
        for n in names:
            x, y, pitch = pose[n]
            cell = (int(x), int(y))
            cur_xy[n] = cell
            cur_pitch[n] = int(pitch) % 360
            cur_loaded[n] = n in carrying
            by_cell.setdefault(cell, []).append(n)
            if not (1 <= cell[0] <= 20 and 1 <= cell[1] <= 20):
                online_n_illegal_motion += 1
            elif cell in move_blocked:
                # Walls or station centers (pickup/dropoff) — not traversable.
                online_n_hard_wall += 1
        for _cell, ags in by_cell.items():
            if len(ags) > 1:
                online_n_collisions += 1
        if _audit_prev_xy:
            for a in names:
                for b in names:
                    if a >= b:
                        continue
                    pa, pb = _audit_prev_xy[a], _audit_prev_xy[b]
                    ca, cb = cur_xy[a], cur_xy[b]
                    if pa == cb and pb == ca and pa != pb:
                        online_n_swaps += 1
            for n in names:
                pa = _audit_prev_xy[n]
                pb = cur_xy[n]
                dist = abs(pa[0] - pb[0]) + abs(pa[1] - pb[1])
                pa_p = _audit_prev_pitch[n]
                pb_p = cur_pitch[n]
                dp = (pb_p - pa_p) % 360
                # Pickup/unload must dwell 1s in place (loaded edge on stay).
                prev_ld = bool(_audit_prev_loaded.get(n, False))
                cur_ld = bool(cur_loaded[n])
                if prev_ld != cur_ld and dist != 0:
                    online_n_action_dwell += 1
                if dist == 0:
                    # In-place turn: ±90° or 180° in one second.
                    if dp not in (0, 90, 180, 270):
                        online_n_illegal_motion += 1
                    continue
                if dist != 1:
                    online_n_illegal_motion += 1
                    continue
                # Cannot move and turn in the same second.
                if pa_p != pb_p:
                    online_n_illegal_motion += 1
        _audit_prev_xy.clear()
        _audit_prev_xy.update(cur_xy)
        _audit_prev_pitch.clear()
        _audit_prev_pitch.update(cur_pitch)
        _audit_prev_loaded.clear()
        _audit_prev_loaded.update(cur_loaded)

    def _write_tick(t: int) -> None:
        nonlocal viz_last_t
        _audit_tick()
        block = [_row(n, t) for n in names]
        if skip_traj:
            # Keep only the latest pose row (enough for _last_*; no GB traj).
            for n, r in zip(names, block):
                steps[n] = [r]
        else:
            for n, r in zip(names, block):
                steps[n].append(r)
        if viz_on and viz_writer is not None and int(t) > int(viz_last_t):
            for r in block:
                viz_writer.writerow({k: r.get(k, "") for k in TRAJ_HEADER})
            viz_last_t = int(t)
            if int(t) % 10 == 0:
                _flush_viz()
            _maybe_compact_viz()

    def _last_cell(n: str) -> Optional[Cell]:
        seq = steps[n]
        if not seq:
            return None
        r = seq[-1]
        return (int(r["X"]), int(r["Y"]))

    def _last_pitch(n: str) -> int:
        seq = steps[n]
        if not seq:
            return int(pose[n][2]) % 360
        return int(seq[-1].get("pitch") or 0) % 360

    if viz_on:
        _open_viz(fresh=True)
    _write_tick(0)
    _flush_viz(force=True)


    stall = 0
    last_done = 0
    while now < int(max_sim_time):
        if time.perf_counter() - t0 >= float(wall_timeout):
            break
        _maybe_refill_lifelong()
        idle = _queue_pending() == 0 and _inflight() == 0
        if idle:
            if not lifelong_random:
                if done >= total:
                    break
            else:
                _maybe_refill_lifelong()
                if _queue_pending() == 0 and _inflight() == 0:
                    # finished initial seed and cannot/should not stream more
                    hit_cap = (
                        lifelong_max_total is not None
                        and total >= int(lifelong_max_total)
                    )
                    if done >= initial_total and (
                        hit_cap or not station_names or not dest_names
                    ):
                        break
                    if done >= total and not stream_on and done < initial_total:
                        break

        force_stay.clear()
        serial_skip_apply = False
        serial_evacuees = set()
        for n in list(escape_ttl.keys()):
            escape_ttl[n] = int(escape_ttl[n]) - 1
            if escape_ttl[n] <= 0:
                escape_ttl.pop(n, None)
                escape_goal.pop(n, None)
        # Serial mode: (re)elect lead whenever missing or finished.
        if serial_mode:
            if serial_lead is not None and serial_lead not in carrying:
                serial_lead = None
            if serial_lead is None and carrying:
                _occ_elect = {pose[a][:2]: a for a in names}

                def _sk(n: str):
                    cell = pose[n][:2]
                    task = carrying.get(n) or {}
                    pads = unload_pads(str(task.get("destination") or ""))
                    if not pads:
                        return (1, 1, 99, n)
                    best_reach = 999
                    best_manh = 99
                    deadend_busy = 0
                    for p in pads:
                        best_manh = min(best_manh, _manh(cell, p))
                        if cell == p:
                            best_reach = 0
                            continue
                        pl = _bfs_path_cells(cell, p, move_blocked)
                        if pl:
                            best_reach = min(best_reach, len(pl))
                        # Q8: deprioritize cul-de-sac pad if tube occupied.
                        if (
                            (bool(dense_maze) or bool(serial_pack))
                            and _env_flag_on("GREED_DEADEND_TUBE", True)
                        ):
                            _pd = sum(
                                1
                                for nb in _neighbors4(p)
                                if nb not in move_blocked
                                and 1 <= nb[0] <= 20
                                and 1 <= nb[1] <= 20
                            )
                            if _pd <= 1:
                                for nb in _neighbors4(p):
                                    if nb in move_blocked:
                                        continue
                                    who = _occ_elect.get(nb)
                                    if who is not None and who != n:
                                        deadend_busy = 1
                                        break
                                who_p = _occ_elect.get(p)
                                if who_p is not None and who_p != n:
                                    deadend_busy = 1
                    if best_reach < 999:
                        return (deadend_busy, 0, best_reach, n)
                    return (deadend_busy, 1, best_manh, n)

                _pool = [
                    n for n in carrying if n not in serial_skip_leads
                ] or list(carrying)
                serial_lead = min(_pool, key=_sk)
                wait_pri[serial_lead] = (
                    float(wait_pri.get(serial_lead, 0.0)) + 2000.0
                )
                escape_goal.pop(serial_lead, None)
                escape_ttl.pop(serial_lead, None)
                # Mid dense: also peel non-lead carriers that sit on the lead
                # corridor (Cluster B). SH / endgame leave this alone.
                mid_park_carriers = (
                    bool(is_synth)
                    and (bool(dense_maze) or bool(serial_pack))
                    and (not lifelong_random)
                    and (not _endgame_active())
                    and _env_flag_on("GREED_MID_THROAT", True)
                    and _env_flag_on("GREED_MID_PARK_CARRIERS", True)
                )
                lead_corridor: Set[Cell] = set()
                if mid_park_carriers and serial_lead in carrying:
                    _lp = unload_pads(
                        str(
                            (carrying.get(serial_lead) or {}).get(
                                "destination"
                            )
                            or ""
                        )
                    )
                    if _lp:
                        _lg = min(
                            _lp, key=lambda c: (_manh(pose[serial_lead][:2], c), c)
                        )
                        _ph = _bfs_path_cells(
                            pose[serial_lead][:2], _lg, move_blocked
                        )
                        lead_corridor = set(_ph[:20]) | {_lg}
                for agv in names:
                    if agv == serial_lead:
                        continue
                    if agv in assigned:
                        task = assigned.pop(agv)
                        st = str(task.get("start_point") or "")
                        if approach_station.get(st) == agv:
                            approach_station.pop(st, None)
                    park_c = home.get(agv)
                    if park_c is not None and agv not in carrying:
                        escape_goal[agv] = park_c
                        escape_ttl[agv] = 180
                    elif (
                        mid_park_carriers
                        and agv in carrying
                        and pose[agv][:2] in lead_corridor
                    ):
                        own_pads = set(
                            unload_pads(
                                str(
                                    (carrying.get(agv) or {}).get(
                                        "destination"
                                    )
                                    or ""
                                )
                            )
                        )
                        if pose[agv][:2] in own_pads:
                            continue
                        dest_c = None
                        if own_pads:
                            dest_c = min(
                                own_pads,
                                key=lambda c: (_manh(pose[agv][:2], c), c),
                            )
                        if dest_c is None:
                            dest_c = park_c
                        if dest_c is not None:
                            escape_goal[agv] = dest_c
                            escape_ttl[agv] = 180
            # Keep claiming while serial so emptied fleet can fetch next task,
            # except hard-endgame with inflight work (avoid pad pile-ups).
            if not (_endgame_hold() and (carrying or assigned)):
                claim_freeze_until = min(int(claim_freeze_until), int(now))

        # P3: late remaining → force serial + walls-only nav.
        # Soft endgame respects reenter cool (10079: OFF@91 then immediate
        # ON trapped Ratchet↔Ironhide in a 1-wide tube). Hard hold bypasses
        # cool but still respects endgame-unstuck ban.
        if (
            use_serial
            and _endgame_active()
            and not serial_mode
            and (bool(carrying) or bool(assigned))
            and int(now) >= int(serial_endgame_ban_until)
            and (_endgame_hold() or not _serial_reenter_blocked())
        ):
            _hard_eg = bool(_endgame_hold())
            if _serial_ai_allow("endgame", hard_force=_hard_eg):
                serial_mode = True
                _enter_serial_fleet()
                claim_freeze_until = int(now) + (40 if carrying else 0)
                serial_lead = None
                serial_rotate_cool_until = int(now) + 400
                # Park non-carriers off pads/stations so the last task can finish.
                pad_cells = set(dropoffs.values()) | set(pickups.values())
                for agv in names:
                    if agv in carrying or agv in assigned or agv in force_stay:
                        continue
                    cell = pose[agv][:2]
                    if cell not in pad_cells and all(
                        _manh(cell, p) > 1 for p in pad_cells
                    ):
                        continue
                    park_c = home.get(agv)
                    if park_c is None:
                        continue
                    escape_goal[agv] = park_c
                    escape_ttl[agv] = 180
                    face_commit.pop(agv, None)
                print(
                    f"[greed_coop] serial-mode ON (endgame) t={now} "
                    f"done={done}/{total} carry={len(carrying)} "
                    f"approach={len(assigned)}",
                    flush=True,
                )

        # Progress watchdog: no done↑ for 30s wall → serial + evacuate.
        if (
            use_serial
            and not serial_mode
            and not _serial_reenter_blocked()
            and not _mid_serial_enter_blocked()
            and not lifelong_random
            and int(done) < int(total)
            and (bool(carrying) or bool(assigned))
            and (time.perf_counter() - float(last_progress_wall)) >= 30.0
        ):
            if _serial_ai_allow("watchdog", hard_force=False):
                serial_mode = True
                _enter_serial_fleet()
                claim_freeze_until = int(now)
                serial_lead = None
                _evacuate_blockers(ttl=96)
                last_progress_wall = time.perf_counter()
                print(
                    f"[greed_coop] serial-mode ON (watchdog) t={now} "
                    f"done={done}/{total} carry={len(carrying)} "
                    f"approach={len(assigned)}",
                    flush=True,
                )

        # PureCtrl propose: SerialNet may enter mid-pack under urgent pressure
        # (not only heuristic gate). High confidence only to avoid thrash.
        if (
            use_serial
            and pure_ctrl is not None
            and getattr(pure_ctrl, "serial_ready", False)
            and not serial_mode
            and not _serial_reenter_blocked()
            and not _mid_serial_enter_blocked()
            and not lifelong_random
            and int(done) < int(total)
            and (bool(carrying) or bool(assigned))
            and int(now) % 50 == 0
            and int(now) >= int(serial_reenter_cool_until)
        ):
            try:
                _obs_p = _build_ctrl_obs()
            except Exception:  # noqa: BLE001
                _obs_p = None
            if (
                _obs_p is not None
                and float(_obs_p[2]) >= 0.20  # urgent pending
                and float(_obs_p[0]) >= 0.30  # past early game
                and float(_obs_p[7]) <= 0.55  # wall pressure
            ):
                _want_p, _lead_p = pure_ctrl.serial.decide(
                    _obs_p,
                    t=int(now),
                    n_agents=len(names),
                    heuristic_fire=False,
                )
                if _want_p and float(getattr(pure_ctrl.serial, "last_p_on", 0)) >= 0.62:
                    n_serial_ai_allow += 1
                    serial_mode = True
                    _enter_serial_fleet()
                    claim_freeze_until = int(now)
                    if 0 <= int(_lead_p) < len(names):
                        serial_lead = names[int(_lead_p)]
                    else:
                        serial_lead = None
                    _evacuate_blockers(ttl=80)
                    print(
                        f"[greed_coop] serial-mode ON (serial-net) t={now} "
                        f"done={done}/{total} p={pure_ctrl.serial.last_p_on:.2f} "
                        f"carry={len(carrying)} approach={len(assigned)}",
                        flush=True,
                    )

        # Sticky ban window: drain without re-entering serial.
        # v12 P2: also rotate preferred lead during ban (force-rot needs
        # serial_mode; otherwise rot stays 0 while sticky plateau burns).
        if (
            not serial_mode
            and int(mid_serial_sticky_done) >= 0
            and int(done) == int(mid_serial_sticky_done)
            and bool(is_synth)
            and (bool(dense_maze) or bool(serial_pack))
            and (not lifelong_random)
            and (not _endgame_active())
            and _env_flag_on("GREED_MID_BAN_DRAIN", True)
            and now % 200 == 0
            and int(done) < int(total)
        ):
            _evacuate_blockers(ttl=160)
            _sticky_force_rotate_pick(tag="ban-drain")

        _claim()
        _try_pickup_rise()
        _try_unload()
        if (
            not lifelong_random
            and done >= total
            and _queue_pending() == 0
            and _inflight() == 0
        ):
            now += 1
            _write_tick(now)
            break

        for agv, task in list(assigned.items()):
            st = str(task.get("start_point") or "")
            pad = pickups.get(st)
            if not pad:
                continue
            door = _pickup_approach(pad)
            if pose[agv][:2] == door:
                force_stay.add(agv)
        for agv in list(carrying.keys()):
            pads = set(unload_pads(str(carrying[agv].get("destination") or "")))
            if pose[agv][:2] not in pads:
                continue
            # Serial: only the lead may dwell on a pad. Non-lead pad campers
            # must remain movable so hole-cascade / retreat can unjam pockets.
            if serial_mode and agv != serial_lead:
                continue
            force_stay.add(agv)

        if stall > 0 and stall % 120 == 0:
            _assign_escape()


        # --- AI livelock detect + soft unlock + serial enter ---
        _sync_ctx()
        recovery_mod.tick_recovery(ctx)
        _load_ctx()

        true_goals = _goals_and_priority()
        goals = dict(true_goals)
        # Pad-egress (every tick): motion goals + meet_pri; keep true unload goals.
        # Serial mode: skip egress/contested rewrites so the lead keeps a direct
        # unload goal (those gates are what freeze cblock=0 jams).
        if use_rrsc and not serial_mode and use_pgcp:
            eg0 = int(progress.n_pad_egress)
            _pos = {n: pose[n][:2] for n in names}
            goals, meet_pri = apply_pad_egress(
                progress,
                stage_goals=goals,
                carrying=set(carrying),
                assigned=set(assigned),
                goals=true_goals,
                positions=_pos,
                blocked=blocked,
                force_stay=force_stay,
                rule_sys=rule_sys,
                priority=meet_pri
                or {
                    n: (
                        1e6
                        if n in carrying
                        else 1e5
                        if n in assigned
                        else 0.0
                    )
                    for n in names
                },
                last_unload_pad=last_unload_pad,
                near_pad_deg2=near_pad_deg2,
            )
            meet_stats.n_pad_egress += int(progress.n_pad_egress) - eg0
            e4_on = e4_sticky_enabled(len(names), near_pad_deg2)
            for n in list(last_unload_pad.keys()):
                if n in carrying or n in assigned:
                    last_unload_pad.pop(n, None)
                    continue
                # E4: keep pad memory while agent remains on a deg≤2 throat.
                if e4_on and n in _pos and cell_degree(_pos[n], blocked) <= 2:
                    continue
                if n not in progress.egress_agents:
                    last_unload_pad.pop(n, None)
            # Contested station gate every tick (not only on meeting) so
            # non-holders do not rush the throat between meetings.
            g0 = int(progress.n_dest_gates)
            goals = rewrite_contested_destinations(
                progress,
                stage_goals=goals,
                carrying=set(carrying),
                goals=true_goals,
                positions=_pos,
                blocked=blocked,
                rule_sys=rule_sys,
                blocked_streak=blocked_streak,
                home=home,
                near_pad_deg2=near_pad_deg2,
            )
            meet_stats.n_dest_gates += int(progress.n_dest_gates) - g0
            if progress.lock_holder and progress.lock_holder in meet_pri:
                meet_pri[progress.lock_holder] = (
                    float(meet_pri[progress.lock_holder]) + 3e5
                )
        elif serial_mode and serial_lead:
            meet_pri = {
                n: (
                    5e6
                    if n == serial_lead
                    else 1e6
                    if n in carrying
                    else 0.0
                )
                for n in names
            }
        # Pad serialization for MCTS/xfmr only. Under global rule AI, HOLD_PAD
        # parks carriers far from unload pads and causes permanent livelock.
        active_unloaders: Set[str] = set()
        if traffic is not None and not use_rules and not use_glocal and not use_rrsc:
            pads_of: Dict[str, List[Cell]] = {
                n: unload_pads(str(carrying[n].get("destination") or ""))
                for n in carrying
            }
            temps = assign_temp_tasks(
                traffic,
                names=names,
                positions={n: pose[n][:2] for n in names},
                primary_goals=goals,
                carrying=set(carrying),
                assigned=set(assigned),
                force_stay=force_stay,
                blocked=blocked,
                unload_pads_of=pads_of,
                stall=stall,
                wait_pri=wait_pri,
                stall_on=40,
                max_active_unloaders=2,
                sticky_winners=sticky_winners,
            )
            for n, (kind, tgt) in temps.items():
                if kind == TempTask.DELIVER:
                    if n in carrying and tgt is not None:
                        pads = pads_of.get(n) or []
                        goals[n] = (
                            min(pads, key=lambda c: (_manh(pose[n][:2], c), c))
                            if pads
                            else tgt
                        )
                        active_unloaders.add(n)
                    elif tgt is not None:
                        goals[n] = tgt
                    continue
                temp_counts[kind.value] += 1
                n_temp_overrides += 1
                if kind == TempTask.WAIT:
                    force_stay.add(n)
                elif kind in (TempTask.HOLD_PAD, TempTask.PARK, TempTask.CLEAR):
                    cell = pose[n][:2]
                    if tgt is not None and cell == tgt:
                        force_stay.add(n)
                    elif tgt is not None:
                        goals[n] = tgt
                    else:
                        force_stay.add(n)
                elif tgt is not None:
                    goals[n] = tgt
        elif use_rules or use_rrsc:
            active_unloaders = set(carrying)
        elif use_glocal:
            active_unloaders = set(carrying)

        active = [n for n in names if n not in force_stay]
        pos_now = {n: pose[n][:2] for n in names}
        # Serial: hard-step approacher / single-file sliding (or fall through).
        _sync_ctx()
        ctx.goals = goals
        ctx.meet_pri = meet_pri
        ctx.true_goals = true_goals
        ctx.pos_now = pos_now
        _ser_desired = maybe_serial_desired(ctx) if use_serial else None
        _load_ctx()
        if not use_serial:
            serial_mode = False
            serial_lead = None
        goals = getattr(ctx, "goals", goals)
        meet_pri = getattr(ctx, "meet_pri", meet_pri)
        if _ser_desired is not None:
            desired = _ser_desired
        # MRSC: periodic meetings (Pri+StageNet+window PP); between: follow+gap.
        elif use_rrsc and rule_sys is not None and stage_sel is not None:
            n_rrsc_ticks += 1
            n_rule_ticks += 1
            deliver_goals = {n: goals[n] for n in carrying if n in goals}
            pickup_goals = {n: goals[n] for n in assigned if n in goals}
            rule_sys.update_if_needed(
                t=now,
                blocked=blocked,
                poses=pose,
                deliver_goals=deliver_goals,
                pickup_goals=pickup_goals,
                loaded=set(carrying),
                force=(now == 0) or (stall > 0 and stall % 120 == 0),
                stall=stall,
            )
            # Tick cooldowns once per sim step.
            for _cool in (clear_cool, yield_cool):
                for k in list(_cool.keys()):
                    if _cool[k] > 0:
                        _cool[k] -= 1
            remaining = int(total) - int(done)
            no_prog = update_progress(
                progress,
                done=int(done),
                carrying=set(carrying),
                poses=pose,
                goals=true_goals,
            )
            if facn is not None:
                # same-dest cluster size + agents on deg≤2 near drops
                from collections import Counter

                _pads = list(dropoffs.values())
                _gcount = Counter(
                    true_goals[n] for n in carrying if n in true_goals
                )
                same_cl = int(max(_gcount.values()) if _gcount else 0)
                throat = 0
                for _n, _p in pose.items():
                    _c = _p[:2]
                    if cell_degree(_c, blocked) > 2:
                        continue
                    if any(_manh(_c, dp) <= 6 for dp in _pads):
                        throat += 1
                # Rate-limit lives inside FacnController (MIN_GAP / period).
                # Always tick FACN so claim_hunger / phase edges stay live.
                dr = float(done - done_at_facn) / float(
                    max(1, int(now) - int(facn.last_update_t))
                )
                _prev_updates = int(getattr(facn, "n_updates", 0))
                from greed_coop_mcts.urgent_tasks import is_urgent

                _u_pend = sum(
                    1
                    for qq in queues.values()
                    for t in qq
                    if is_urgent(t)
                )
                _u_fly = sum(
                    1
                    for bag in (carrying, assigned)
                    for t in bag.values()
                    if is_urgent(t)
                )
                base_fleet_busy = facn.maybe_update(
                    int(now),
                    busy=len(carrying) + len(assigned),
                    idle=sum(
                        1
                        for n in names
                        if n not in carrying and n not in assigned
                    ),
                    remaining=int(total) - int(done),
                    done_rate=dr,
                    stall=int(stall),
                    avg_h=float(recent_commit_h),
                    n_repair_win=int(
                        getattr(meet_stats, "n_window_repairs", 0)
                    ),
                    conflict_heat=0.0,
                    region_occ=float(sum_region_occ)
                    / float(max(1, n_parallel_samples)),
                    n_dest_gates=int(progress.n_dest_gates),
                    same_dest_cluster=same_cl,
                    throat_occ=throat,
                    no_prog=bool(no_prog),
                    total=int(total),
                    serial_on=bool(serial_mode),
                    urgent_pending=int(_u_pend),
                    urgent_inflight=int(_u_fly),
                    agv_poses={n: pose[n] for n in names if n in pose},
                )
                if _pack_k_cap is not None:
                    base_fleet_busy = min(
                        int(base_fleet_busy), int(_pack_k_cap)
                    )
                if int(getattr(facn, "n_updates", 0)) > _prev_updates:
                    done_at_facn = int(done)
            dense = len(names) >= 12
            # Busy pulse kept: SH11-class needs emergency K↓; FACN alone insufficient.
            if no_prog:
                trigger_progress_response(progress, n_agents=len(names))
                if dense or int(stall) >= 40:
                    meet_stats.n_prog_widen += 1
            do_meet = should_meet(
                t=now, stall=stall, last_meet_t=last_meet_t
            )
            # Dense: replan often under no-progress. Sparse: avoid meet thrash (SH17).
            if no_prog and dense and (now - last_meet_t) >= 4:
                do_meet = True
            elif no_prog and (not dense) and stall >= 40 and (now - last_meet_t) >= 8:
                do_meet = True
            cur_meet_w = adaptive_meet_w(
                stall=stall,
                avg_committed=recent_commit_h,
                no_task_progress=bool(no_prog and (dense or stall >= 40)),
            )
            if cur_meet_w > MEET_W:
                meet_stats.n_adapt_widen += 1
            if do_meet:
                # Re-decide fleet concurrency K at every Meeting (opt-in).
                # SEARCH: short-window sim argmax K (after PathCommits).
                _pending_meet_k_search = False
                _pending_meet_k_ctx = None
                _meet_k = str(os.environ.get("GREED_FACN_MEET_K", "1")).strip().lower()
                if (
                    facn is not None
                    and _meet_k not in ("0", "false", "off", "no")
                ):
                    from collections import Counter

                    from greed_coop_mcts.meeting_k_oracle import meet_k_search_enabled
                    from greed_coop_mcts.urgent_tasks import is_urgent as _is_u

                    _pads_m = list(dropoffs.values())
                    _gcount_m = Counter(
                        true_goals[n] for n in carrying if n in true_goals
                    )
                    _same_m = int(max(_gcount_m.values()) if _gcount_m else 0)
                    _throat_m = 0
                    for _n, _p in pose.items():
                        _c = _p[:2]
                        if cell_degree(_c, blocked) > 2:
                            continue
                        if any(_manh(_c, dp) <= 6 for dp in _pads_m):
                            _throat_m += 1
                    _u_pend_m = sum(
                        1
                        for qq in queues.values()
                        for t in qq
                        if _is_u(t)
                    )
                    _u_fly_m = sum(
                        1
                        for bag in (carrying, assigned)
                        for t in bag.values()
                        if _is_u(t)
                    )
                    _busy_m = len(carrying) + len(assigned)
                    _idle_m = sum(
                        1
                        for n in names
                        if n not in carrying and n not in assigned
                    )
                    _dr_m = float(done - done_at_facn) / float(
                        max(1, int(now) - int(facn.last_update_t))
                    )
                    # Short-window K search runs AFTER PathCommits exist
                    # (see below). Neural meet-K applies immediately.
                    _pending_meet_k_search = bool(meet_k_search_enabled())
                    if not _pending_meet_k_search:
                        base_fleet_busy = facn.maybe_update(
                            int(now),
                            busy=_busy_m,
                            idle=_idle_m,
                            remaining=int(total) - int(done),
                            done_rate=_dr_m,
                            stall=int(stall),
                            avg_h=float(recent_commit_h),
                            n_repair_win=int(
                                getattr(meet_stats, "n_window_repairs", 0)
                            ),
                            conflict_heat=0.0,
                            region_occ=float(sum_region_occ)
                            / float(max(1, n_parallel_samples)),
                            n_dest_gates=int(progress.n_dest_gates),
                            same_dest_cluster=_same_m,
                            throat_occ=_throat_m,
                            no_prog=bool(no_prog),
                            force=True,
                            total=int(total),
                            serial_on=bool(serial_mode),
                            urgent_pending=int(_u_pend_m),
                            urgent_inflight=int(_u_fly_m),
                            agv_poses={n: pose[n] for n in names if n in pose},
                        )
                        # Absolute Meeting K: stick net target, no anti-starve floor.
                        _meet_abs = int(facn.k_tbc) + int(facn.delta)
                        _meet_abs = int(
                            max(
                                2,
                                min(
                                    int(facn.n_agents),
                                    16,
                                    _meet_abs,
                                ),
                            )
                        )
                        facn.meet_override_k = int(_meet_abs)
                        base_fleet_busy = int(_meet_abs)
                        if _pack_k_cap is not None:
                            _pack_k_cap = max(
                                int(_pack_k_cap), int(base_fleet_busy)
                            )
                        if now == 0 or (now % max(1, MEET_H * 8) == 0):
                            print(
                                f"[facn-meet] t={now} K={int(base_fleet_busy)} "
                                f"d={int(facn.delta)}",
                                flush=True,
                            )
                        done_at_facn = int(done)
                    else:
                        # Keep prior K until commits are ready for window sim.
                        _pending_meet_k_ctx = {
                            "busy": _busy_m,
                            "idle": _idle_m,
                            "u_pend": int(_u_pend_m),
                            "u_fly": int(_u_fly_m),
                            "dr": _dr_m,
                            "throat": _throat_m,
                            "same": _same_m,
                        }

                from greed_coop_mcts.urgent_tasks import is_urgent, parse_remaining_time

                _urg: set = set()
                _rt: dict = {}
                for _bag in (carrying, assigned):
                    for _n, _t in _bag.items():
                        if is_urgent(_t):
                            _urg.add(_n)
                            _r = parse_remaining_time(_t.get("remaining_time"))
                            if _r is not None:
                                _rt[_n] = int(_r)
                if midgame_pol is not None and hasattr(midgame_pol, "begin_meeting"):
                    _busy = set(carrying) | set(assigned)
                    _sum_manh = 0.0
                    for _n in _busy:
                        _c = pose[_n][:2]
                        _g = true_goals.get(_n, _c)
                        _sum_manh += float(
                            abs(_c[0] - _g[0]) + abs(_c[1] - _g[1])
                        )
                    midgame_pol.begin_meeting(
                        int(now),
                        {
                            "done": int(done),
                            "stall": int(stall),
                            "sum_manh_busy": float(_sum_manh),
                            "sum_streak": float(
                                sum(int(blocked_streak.get(n, 0)) for n in names)
                            ),
                        },
                    )
                _use_stage_search = False
                try:
                    from greed_coop_mcts.meeting_stage_search import (
                        search_one_meeting,
                        stage_search_enabled,
                    )

                    _use_stage_search = bool(
                        stage_search_enabled() and midgame_pol is not None
                    )
                except Exception:  # noqa: BLE001
                    _use_stage_search = False
                if _use_stage_search:
                    _sr = search_one_meeting(
                        t=now,
                        names=names,
                        poses=pose,
                        goals=true_goals,
                        blocked=blocked,
                        force_stay=force_stay,
                        carrying=carrying,
                        assigned=assigned,
                        blocked_streak=blocked_streak,
                        wait_pri=wait_pri,
                        rule_sys=rule_sys,
                        stage_sel=stage_sel,
                        region_cap=region_cap,
                        existing_commits=path_commits,
                        meet_w=cur_meet_w,
                        stall=int(stall),
                        remaining=remaining,
                        progress=progress,
                        home=home,
                        last_unload_pad=last_unload_pad,
                        near_pad_deg2=near_pad_deg2,
                        urgent_agents=_urg,
                        remaining_time=_rt,
                        assign_policy=runtime_assign_policy,
                        midgame_pol=midgame_pol,
                        pickups=list(pickups.values()) if pickups else [],
                        dropoffs=list(dropoffs.values()) if dropoffs else [],
                        done=int(done),
                        total=int(total),
                        unload_pad_fn=unload_pads,
                        stats=meet_stats,
                    )
                    meet_contracts = _sr.contracts
                    path_commits = _sr.commits
                    meet_pri = _sr.pri
                    desired = _sr.desired
                    if _sr.progress is not None:
                        progress = _sr.progress
                    # Keep winning Meeting labels on the live midgame policy.
                    if _sr.steps:
                        midgame_pol.rollout.steps.extend(_sr.steps)
                    if now == 0 or (now % max(1, MEET_H * 4) == 0):
                        print(
                            f"[stage-search] t={now} kind={_sr.kind} "
                            f"H={_sr.H:.3f} H_meet={_sr.H_meet:.3f} "
                            f"H_greedy={_sr.H_greedy:.3f}",
                            flush=True,
                        )
                else:
                    meet_contracts, path_commits, meet_pri, desired = run_meeting(
                        t=now,
                        names=names,
                        poses=pose,
                        goals=true_goals,
                        blocked=blocked,
                        force_stay=force_stay,
                        carrying=set(carrying),
                        assigned=set(assigned),
                        blocked_streak=blocked_streak,
                        wait_pri=wait_pri,
                        rule_sys=rule_sys,
                        stage_sel=stage_sel,
                        region_cap=region_cap,
                        existing_commits=path_commits,
                        meet_w=cur_meet_w,
                        stall=int(stall),
                        remaining=remaining,
                        stats=meet_stats,
                        progress=progress,
                        home=home,
                        last_unload_pad=last_unload_pad,
                        near_pad_deg2=near_pad_deg2,
                        urgent_agents=_urg,
                        remaining_time=_rt,
                        assign_policy=runtime_assign_policy,
                        joint_policy=midgame_pol,
                        pickups=list(pickups.values()) if pickups else [],
                        dropoffs=list(dropoffs.values()) if dropoffs else [],
                        done=int(done),
                        total=int(total),
                    )
                # True Meeting-K teacher: roll each K on the new commits.
                if (
                    facn is not None
                    and _pending_meet_k_search
                    and _pending_meet_k_ctx is not None
                ):
                    from greed_coop_mcts.facn_net import FacnStep, k_to_class
                    from greed_coop_mcts.meeting_k_oracle import (
                        apply_meeting_k,
                        search_best_meeting_k,
                    )

                    _ctxk = _pending_meet_k_ctx
                    _best_k, _feat_m, _hs, _scored = search_best_meeting_k(
                        facn=facn,
                        names=names,
                        poses=pose,
                        commits=path_commits,
                        goals=true_goals,
                        carrying=carrying,
                        assigned=assigned,
                        queues=queues,
                        blocked_streak=blocked_streak,
                        force_stay=force_stay,
                        unload_pad_fn=unload_pads,
                        horizon=int(cur_meet_w),
                        done=int(done),
                        stall=int(stall),
                        now=int(now),
                        busy=int(_ctxk["busy"]),
                        idle=int(_ctxk["idle"]),
                        remaining=int(total) - int(done),
                        total=int(total),
                        done_rate=float(_ctxk["dr"]),
                        serial_on=bool(serial_mode),
                        urgent_pending=int(_ctxk["u_pend"]),
                        urgent_inflight=int(_ctxk["u_fly"]),
                        throat_occ=int(_ctxk["throat"]),
                        same_dest_cluster=int(_ctxk["same"]),
                        region_occ=float(sum_region_occ)
                        / float(max(1, n_parallel_samples)),
                        n_dest_gates=int(progress.n_dest_gates),
                        n_repair_win=int(
                            getattr(meet_stats, "n_window_repairs", 0)
                        ),
                        avg_h=float(recent_commit_h),
                    )
                    base_fleet_busy = apply_meeting_k(
                        facn,
                        int(_best_k),
                        remaining=int(total) - int(done),
                    )
                    # Meeting K must not be clipped by dense pack throttle.
                    if _pack_k_cap is not None:
                        _pack_k_cap = max(int(_pack_k_cap), int(base_fleet_busy))
                    facn.last_update_t = int(now)
                    facn.n_updates = int(getattr(facn, "n_updates", 0)) + 1
                    done_at_facn = int(done)
                    if getattr(facn, "record", False):
                        facn.rollout.append(
                            FacnStep(
                                feats=_feat_m.astype(np.float32),
                                action=int(k_to_class(int(_best_k))),
                                log_prob=0.0,
                            )
                        )
                    if now == 0 or (now % max(1, MEET_H * 4) == 0):
                        _top = sorted(_scored, key=lambda x: -x[1])[:3]
                        _spread = (
                            max(s for _, s in _scored) - min(s for _, s in _scored)
                            if _scored
                            else 0.0
                        )
                        print(
                            f"[facn-meet-sim] t={now} K*={int(_best_k)} "
                            f"deploy={int(base_fleet_busy)} H={_hs:.2f} "
                            f"spread={_spread:.2f} top={_top}",
                            flush=True,
                        )
                last_meet_t = int(now)
            else:
                desired = follow_contract_step(
                    names=names,
                    poses=pose,
                    contracts=meet_contracts,
                    commits=path_commits,
                    blocked=blocked,
                    force_stay=force_stay,
                    priority=meet_pri,
                    rule_sys=rule_sys,
                )
                _bene = altruism.beneficiary
                desired = local_gap_yield(
                    names=names,
                    poses=pose,
                    desired=desired,
                    priority=meet_pri,
                    goals=goals,
                    blocked=blocked,
                    force_stay=force_stay,
                    carrying=set(carrying),
                    stats=meet_stats,
                    yield_cool=yield_cool,
                    beneficiary=_bene,
                    yield_gate=(
                        (
                            lambda mover, blocker, _b=_bene, _c=set(carrying), _p=meet_pri: focal_gap_ok(
                                mover=mover,
                                blocker=blocker,
                                beneficiary=_b,
                                carrying=_c,
                                priority=_p,
                            )
                        )
                        if should_pgfa(
                            stall=stall,
                            remaining=remaining,
                            carrying=set(carrying),
                            blocked_streak=blocked_streak,
                            n_switches=int(altruism.n_switches),
                        )
                        else None
                    ),
                )
            _pri_fallback = meet_pri or {
                n: (
                    1e6
                    if n in carrying
                    else 1e5
                    if n in assigned
                    else 0.0
                )
                for n in names
            }
            # PGFA: single altruism channel (focal beneficiary + progress gate).
            if use_pgfa and should_pgfa(
                stall=stall,
                remaining=remaining,
                carrying=set(carrying),
                blocked_streak=blocked_streak,
                n_switches=int(altruism.n_switches),
            ):
                desired = apply_focal_altruism(
                    state=altruism,
                    names=names,
                    poses=pose,
                    desired=desired,
                    goals=goals,
                    home=home,
                    blocked=blocked,
                    force_stay=force_stay,
                    carrying=set(carrying),
                    assigned=set(assigned),
                    priority=_pri_fallback,
                    blocked_streak=blocked_streak,
                    rule_sys=rule_sys,
                    stall=int(stall),
                    remaining=int(remaining),
                    stats=meet_stats,
                    progress=progress,
                )
                endgame_lead = altruism.beneficiary
                endgame_lead_goal = altruism.beneficiary_goal
            elif should_idle_corridor_clear(
                stall=stall,
                carrying=set(carrying),
                blocked_streak=blocked_streak,
                remaining=remaining,
            ):
                # Keep when PGFA inactive: hygiene alone under-clears SH10 throats.
                desired = apply_idle_corridor_clear(
                    names=names,
                    poses=pose,
                    desired=desired,
                    goals=goals,
                    home=home,
                    blocked=blocked,
                    force_stay=force_stay,
                    carrying=set(carrying),
                    assigned=set(assigned),
                    priority=_pri_fallback,
                    rule_sys=rule_sys,
                    stats=meet_stats,
                    clear_cool=clear_cool,
                    remaining=remaining,
                )
            else:
                endgame_lead = None
                endgame_lead_goal = None

            # Idle hygiene: don't camp on deg≤2 carrier corridors.
            desired = apply_idle_hygiene(
                progress,
                names=names,
                poses=pose,
                desired=desired,
                goals=goals,
                blocked=blocked,
                force_stay=force_stay,
                carrying=set(carrying),
                assigned=set(assigned),
                rule_sys=rule_sys,
            )
            region_occ = occupancy_from_goals(
                {
                    n: goals[n]
                    for n in names
                    if n in goals and (n in carrying or n in assigned)
                }
            )
            busy_now = len(carrying) + len(assigned)
            sum_parallel_busy += busy_now
            n_parallel_samples += 1
            if region_occ:
                sum_region_occ += float(sum(region_occ.values())) / float(
                    max(1, len(region_occ))
                )
            tick_h_sum = 0
            tick_h_n = 0
            for n in names:
                hlen = len(getattr(path_commits.get(n), "cells", []) or [])
                glocal_stats.n_local_plans += 1
                glocal_stats.sum_path_horizon += max(1, hlen)
                rh_stats.sum_committed_horizon += hlen
                rh_stats.n_horizon_samples += 1
                tick_h_sum += hlen
                tick_h_n += 1
            if tick_h_n > 0:
                # EMA of fleet commit length for adaptive MEET_W.
                recent_commit_h = 0.85 * recent_commit_h + 0.15 * (
                    float(tick_h_sum) / float(tick_h_n)
                )
            last_yielders = set()
            for n in names:
                want = desired.get(n, pose[n][:2])
                if want == pose[n][:2] and n not in force_stay:
                    blocked_streak[n] = int(blocked_streak[n]) + 1
                else:
                    blocked_streak[n] = 0
        # GLocal-RH: stage contracts + committed H-paths + window repair.
        elif use_glocal and rule_sys is not None:
            n_glocal_ticks += 1
            n_rule_ticks += 1
            deliver_goals = {n: goals[n] for n in carrying if n in goals}
            pickup_goals = {n: goals[n] for n in assigned if n in goals}
            rule_sys.update_if_needed(
                t=now,
                blocked=blocked,
                poses=pose,
                deliver_goals=deliver_goals,
                pickup_goals=pickup_goals,
                loaded=set(carrying),
                force=(now == 0) or (stall > 0 and stall % 120 == 0),
                stall=stall,
            )
            pri = {
                n: (
                    1e6
                    if n in carrying
                    else 1e5
                    if n in assigned
                    else float(wait_pri.get(n, 0.0))
                )
                for n in names
            }
            # Traffic shaping while flowing.
            pads_of: Dict[str, List[Cell]] = {
                n: unload_pads(str(carrying[n].get("destination") or ""))
                for n in carrying
            }
            if stall < 25:
                goals, n_stg = staging_goals(
                    carrying=carrying,
                    positions=pos_now,
                    unload_pads_of=pads_of,
                    blocked=blocked,
                    primary_goals=goals,
                    max_per_dest=2,
                )
                rh_stats.n_staging += int(n_stg)

            for n in names:
                if restage_cool[n] > 0:
                    restage_cool[n] -= 1

            # --- Base motion = proven rules path (completion floor) ---
            if stall >= 25:
                desired = {}
                reserved = {pose[n][:2] for n in force_stay}
                order = sorted(
                    names,
                    key=lambda n: (
                        0 if n in carrying else 1 if n in assigned else 2,
                        -float(wait_pri.get(n, 0.0)),
                        n,
                    ),
                )
                for n in order:
                    if n in force_stay:
                        desired[n] = pose[n][:2]
                        continue
                    cur = pose[n][:2]
                    goal = goals.get(n, cur)
                    if n in carrying or n in assigned:
                        others = {
                            pose[m][:2]
                            for m in names
                            if m != n and m not in desired
                        }
                        leave = {
                            pose[m][:2]
                            for m, d in desired.items()
                            if d != pose[m][:2]
                        }
                        nxt = _bfs_next(
                            cur,
                            goal,
                            reserved=reserved | (others - leave),
                            pitch=int(pose[n][2]),
                        )
                    else:
                        nxt = rule_sys.directed_bfs_next(
                            cur,
                            goal,
                            blocked | reserved,
                            start_pitch=int(pose[n][2]),
                        )
                    if nxt in reserved and nxt != cur:
                        nxt = cur
                    desired[n] = nxt
                    reserved.add(nxt)
                path_commits = {}
                last_yielders = set()
            else:
                desired = rule_sys.desired_cells(
                    names=names,
                    poses=pose,
                    goals=goals,
                    blocked=blocked,
                    force_stay=force_stay,
                    priority=pri,
                )
                # RH overlay: commit H-paths; adopt next step only if it does
                # not worsen manh and does not collide with higher-pri next.
                restage_req = {
                    n
                    for n, st in blocked_streak.items()
                    if st >= 20 and n not in force_stay and restage_cool[n] <= 0
                }
                for n in names:
                    pc = path_commits.get(n)
                    if n in force_stay or restage_cool[n] > 0:
                        continue
                    if pc is None or goals.get(n) != getattr(pc, "goal", None):
                        restage_req.add(n)
                for n in restage_req:
                    restage_cool[n] = 16
                if restage_req:
                    rh_stats.n_restage += len(restage_req)
                    glocal_stats.n_restage += len(restage_req)

                rule_sys.issue_contracts(
                    t=now,
                    names=names,
                    poses=pose,
                    goals=goals,
                    blocked=blocked,
                    loaded=set(carrying),
                    assigned=set(assigned),
                    priority=pri,
                    force=(now == 0) or (stall > 0 and stall % 16 == 0),
                    restage=restage_req,
                    yield_cells={},
                )
                path_commits = plan_committed(
                    names=names,
                    positions=pos_now,
                    goals=goals,
                    blocked=blocked,
                    force_stay=force_stay,
                    priority=pri,
                    existing=path_commits,  # type: ignore[arg-type]
                    horizon=RH_HORIZON,
                    replan=restage_req,
                )
                path_commits, n_rep = window_repair(
                    path_commits,  # type: ignore[arg-type]
                    positions=pos_now,
                    goals=goals,
                    blocked=blocked,
                    force_stay=force_stay,
                    window=RH_HORIZON,
                )
                rh_stats.n_window_repairs += int(n_rep)
                rh_stats.n_commits += 1
                claimed = {
                    desired[n]
                    for n in names
                    if n not in force_stay and desired.get(n) != pos_now[n]
                }
                order = sorted(
                    names, key=lambda n: (-float(pri.get(n, 0.0)), n)
                )
                for n in order:
                    pc = path_commits.get(n)
                    if not pc or not getattr(pc, "cells", None):
                        continue
                    if n in force_stay:
                        continue
                    rh_nxt = pc.cells[0]
                    cur = pos_now[n]
                    g = goals.get(n, cur)
                    base = desired.get(n, cur)
                    base_m = abs(base[0] - g[0]) + abs(base[1] - g[1])
                    rh_m = abs(rh_nxt[0] - g[0]) + abs(rh_nxt[1] - g[1])
                    if rh_m > base_m:
                        continue
                    if rh_nxt in claimed and rh_nxt != base:
                        continue
                    # Accept RH step
                    if base in claimed and base != cur:
                        claimed.discard(base)
                    desired[n] = rh_nxt
                    if rh_nxt != cur:
                        claimed.add(rh_nxt)
                for n, pc in path_commits.items():
                    hlen = len(getattr(pc, "cells", []) or [])
                    rh_stats.sum_committed_horizon += hlen
                    rh_stats.n_horizon_samples += 1
                    glocal_stats.n_local_plans += 1
                    glocal_stats.sum_path_horizon += hlen
                sketches = sketches_from_commits(path_commits)  # type: ignore[arg-type]
                _d, residuals, alert = arbitrate_intents(
                    sketches, positions=pos_now, force_stay=force_stay
                )
                glocal_stats.n_residual += len(residuals)
                if alert.cells:
                    glocal_stats.n_conflict_alerts += 1
                last_yielders = set(alert.yielders)

            for n in names:
                want = desired.get(n, pose[n][:2])
                if want == pose[n][:2] and n not in force_stay:
                    blocked_streak[n] = int(blocked_streak[n]) + 1
                else:
                    blocked_streak[n] = 0
            # Match rules fleet pressure on SH03-like density.
            # (max_fleet_busy already set; staging softens pad contention.)
        # Global rule AI: whole map → per-cell one-way; replan on predicted conflict.
        elif use_rules and rule_sys is not None:
            n_rule_ticks += 1
            deliver_goals = {
                n: goals[n] for n in carrying if n in goals
            }
            pickup_goals = {
                n: goals[n] for n in assigned if n in goals
            }
            rule_sys.update_if_needed(
                t=now,
                blocked=blocked,
                poses=pose,
                deliver_goals=deliver_goals,
                pickup_goals=pickup_goals,
                loaded=set(carrying),
                force=(now == 0) or (stall > 0 and stall % 120 == 0),
                stall=stall,
            )
            pri = {
                n: (
                    1e6
                    if n in carrying
                    else 1e5
                    if n in assigned
                    else float(wait_pri.get(n, 0.0))
                )
                for n in names
            }
            # Under stall: carriers/assignees use plain BFS (completion-critical);
            # rule field only guides idle AGVs away from choke points.
            if stall >= 25:
                desired = {}
                reserved = {pose[n][:2] for n in force_stay}
                order = sorted(
                    names,
                    key=lambda n: (
                        0 if n in carrying else 1 if n in assigned else 2,
                        -float(wait_pri.get(n, 0.0)),
                        n,
                    ),
                )
                for n in order:
                    if n in force_stay:
                        desired[n] = pose[n][:2]
                        continue
                    cur = pose[n][:2]
                    goal = goals.get(n, cur)
                    if n in carrying or n in assigned:
                        others = {
                            pose[m][:2]
                            for m in names
                            if m != n and m not in desired
                        }
                        # Allow stepping onto a body if that agent already chose to leave.
                        leave = {
                            pose[m][:2]
                            for m, d in desired.items()
                            if d != pose[m][:2]
                        }
                        nxt = _bfs_next(
                            cur,
                            goal,
                            reserved=reserved | (others - leave),
                            pitch=int(pose[n][2]),
                        )
                    else:
                        nxt = rule_sys.directed_bfs_next(
                            cur,
                            goal,
                            blocked | reserved,
                            start_pitch=int(pose[n][2]),
                        )
                    if nxt in reserved and nxt != cur:
                        nxt = cur
                    desired[n] = nxt
                    reserved.add(nxt)
            else:
                desired = rule_sys.desired_cells(
                    names=names,
                    poses=pose,
                    goals=goals,
                    blocked=blocked,
                    force_stay=force_stay,
                    priority=pri,
                )
        # Prefer trained Transformer joint policy (SCRIMP-style). Fallback: MCTS/BFS.
        elif use_xfmr and xfmr is not None and active:
            n_xfmr_calls += 1
            order = sorted(
                names,
                key=lambda n: (
                    0 if n in active_unloaders else 1 if n in carrying else 2 if n in assigned else 3,
                    n,
                ),
            )
            raise RuntimeError("Transformer policy removed from paper stack")
        else:
            crowded = _need_mcts(pos_now, active)
            stride = 1 if stall < 40 else 3
            solo_unload = len(active_unloaders) <= 2 and len(carrying) <= 3
            run_mcts = crowded and (now % stride == 0) and not solo_unload
            gw, cw, yw = _adaptive_greed_coop(stall, greed_w, coop_w, yield_w)
            if run_mcts:
                n_mcts_calls += 1
                desired = _mats_desired(
                    names=names,
                    pose=pose,
                    goals=goals,
                    blocked=blocked,
                    force_stay=force_stay,
                    net=net,
                    num_simulations=num_simulations,
                    k_proximal=k_proximal,
                    device=device,
                    seed=now,
                    greed_w=gw,
                    coop_w=cw,
                    yield_w=yw,
                    force_mcts=True,
                )
            else:
                desired = {}
                reserved = {pose[n][:2] for n in force_stay}
                order = sorted(
                    names,
                    key=lambda n: (
                        0 if n in active_unloaders else 1 if n in carrying else 2 if n in assigned else 3,
                        n,
                    ),
                )
                for n in order:
                    if n in force_stay:
                        desired[n] = pose[n][:2]
                        continue
                    cur = pose[n][:2]
                    goal = goals.get(n, cur)
                    others = [pose[m][:2] for m in names if m != n]
                    if n in carrying or n in assigned or n in active_unloaders:
                        nxt = _bfs_next(
                            cur,
                            goal,
                            reserved=reserved | set(others),
                            pitch=int(pose[n][2]),
                        )
                        desired[n] = nxt
                        if nxt != cur:
                            reserved.add(nxt)
                        continue
                    ga = greedy_action(cur, goal, others, blocked)
                    nxt = apply_action(cur, ga, blocked)
                    if nxt in reserved:
                        nxt = cur
                    desired[n] = nxt
                    if nxt != cur:
                        reserved.add(nxt)
        for n in force_stay:
            # Serial evacuations assigned a step must not be cancelled by dwell.
            if (
                serial_mode
                and n != serial_lead
                and desired.get(n, pose[n][:2]) != pose[n][:2]
            ):
                continue
            desired[n] = pose[n][:2]

        if not serial_skip_apply:
            _apply_desired(desired)
        if (use_glocal or use_rrsc) and path_commits:
            pos_after = {n: pose[n][:2] for n in names}
            advance_commits_after_move(path_commits, pos_after, desired)
            for n, pc in list(path_commits.items()):
                cells = getattr(pc, "cells", None)
                if not cells:
                    continue
                if pose[n][:2] == cells[0]:
                    cells.pop(0)
        now += 1
        _write_tick(now)

        if done != last_done:
            _delta_done = int(done) - int(last_done)
            last_done = done
            last_progress_wall = time.perf_counter()
            stall = 0
            escape_goal.clear()
            escape_ttl.clear()
            face_commit.clear()
            sticky_winners.clear()
            livelock_det.reset()
            mid_pack_futile_n = 0
            # P1: keep fuse hits across micro-progress (19951 Δdone≤3).
            if _delta_done > 3:
                mid_pack_done_at_off = -1
                mid_pack_fuse_hits = 0
            else:
                mid_pack_done_at_off = int(done)
            mid_serial_sticky_done = -1
            mid_sticky_upgrade_n = 0
            mid_sticky_force_rot_n = 0
            if max(0, int(total) - int(done)) > 1:
                last_task_fallback_n = 0
                serial_skip_leads.clear()
            # Resume parallel RRSC after a successful unload; hard-hold only
            # for the last tasks (soft endgame still exits on progress).
            if serial_mode:
                if _endgame_hold() and int(done) < int(total):
                    serial_lead = None
                    serial_ticks_since_unload = 0
                    serial_stuck_ticks = 0
                    serial_last_cell = None
                    serial_retreat_ttl = 0
                    serial_drain_from.clear()
                    serial_rotate_cool_until = int(now) + 400
                    print(
                        f"[greed_coop] serial-mode HOLD (endgame) t={now} "
                        f"done={done}/{total}",
                        flush=True,
                    )
                else:
                    print(
                        f"[greed_coop] serial-mode OFF (progress) t={now} "
                        f"done={done}/{total}",
                        flush=True,
                    )
                    _exit_serial_fleet(cool=300)
            else:
                serial_ticks_since_unload = 0
                serial_stuck_ticks = 0
                serial_last_cell = None
                serial_retreat_ttl = 0
                serial_drain_from.clear()
        else:
            stall += 1
        # Hard unlock: lifelong recovers early; dense maze recovers mid;
        # other one-shot maps still break very late.
        if lifelong_random:
            _hard_th = 1200
        elif dense_maze or serial_pack:
            _hard_th = 2400
        else:
            _hard_th = 80000
        if stall >= int(_hard_th):
            if lifelong_random or dense_maze or serial_pack:
                n_rel = _release_approachers()
                n_esc = _evacuate_blockers(
                    ttl=96 if (dense_maze or serial_pack) else 72
                )
                # Park only true idles (not carriers/approachers) at home.
                for agv in names:
                    if agv in carrying or agv in assigned or agv in force_stay:
                        continue
                    park_c = home.get(agv)
                    if park_c is None:
                        continue
                    escape_goal[agv] = park_c
                    escape_ttl[agv] = 100
                    n_esc += 1
                face_commit.clear()
                sticky_winners.clear()
                progress.lock_holder = None
                progress.lock_pad = None
                progress.lock_ttl = 0
                if lifelong_random:
                    stream_on = True
                claim_freeze_until = int(now) + (
                    40 if (dense_maze or serial_pack) else 120
                )
                last_stall_drop_t = int(now)
                stall = 0
                unlock_no_prog += 1
                livelock_det.reset()
                if (
                    use_serial
                    and not serial_mode
                    and not _serial_reenter_blocked()
                    and not _mid_serial_enter_blocked()
                    and carrying
                    and _serial_ai_allow("stall-recover", hard_force=False)
                ):
                    serial_mode = True
                    _enter_serial_fleet()

                    def _sk2(n: str):
                        cell = pose[n][:2]
                        task = carrying.get(n) or {}
                        pads = unload_pads(str(task.get("destination") or ""))
                        d = (
                            min((_manh(cell, p) for p in pads), default=99)
                            if pads
                            else 99
                        )
                        return (d, n)

                    serial_lead = min(carrying, key=_sk2)
                    wait_pri[serial_lead] = (
                        float(wait_pri.get(serial_lead, 0.0)) + 2000.0
                    )
                    escape_goal.pop(serial_lead, None)
                    escape_ttl.pop(serial_lead, None)
                    for agv in names:
                        if agv == serial_lead:
                            continue
                        if agv in assigned:
                            task = assigned.pop(agv)
                            st = str(task.get("start_point") or "")
                            if approach_station.get(st) == agv:
                                approach_station.pop(st, None)
                        park_c = home.get(agv)
                        if park_c is not None:
                            escape_goal[agv] = park_c
                            escape_ttl[agv] = 220
                    print(
                        f"[greed_coop] serial-mode ON (stall-recover) "
                        f"t={now} lead={serial_lead} done={done}/{total}",
                        flush=True,
                    )
                if lifelong_random:
                    _maybe_refill_lifelong()
                print(
                    f"[greed_coop] "
                    f"{'lifelong' if lifelong_random else 'dense'} stall-recover "
                    f"t={now} done={done}/{total} released={n_rel} "
                    f"evacuate={n_esc} pending={_queue_pending()}",
                    flush=True,
                )
            else:
                print(
                    f"[greed_coop] stall break t={now} done={done}/{total}",
                    flush=True,
                )
                break

        if progress_every > 0 and (
            now % int(progress_every) == 0 or done == total
        ):
            extra = ""
            if use_rrsc:
                extra = (
                    f" rrsc={n_rrsc_ticks}"
                    f" meet={meet_stats.n_meetings}"
                    f" gap={meet_stats.n_gap_yields}"
                    f" clr={meet_stats.n_corridor_clears}"
                    f" repair={meet_stats.n_window_repairs}"
                    f" stgF={meet_stats.n_stage_final}"
                    f" stgC={meet_stats.n_stage_clear}"
                )
            elif use_glocal:
                extra = (
                    f" glocal={n_glocal_ticks}"
                    f" restage={rh_stats.n_restage}"
                    f" repair={rh_stats.n_window_repairs}"
                    f" stage={rh_stats.n_staging}"
                    f" H={rh_stats.avg_committed_horizon():.1f}"
                )
            print(
                f"  [{sid}/gcm] t={now} done={done}/{total} "
                f"carry={len(carrying)} approach={len(assigned)} "
                f"mcts={n_mcts_calls} xfmr={n_xfmr_calls} rules={n_rule_ticks} "
                f"replan={getattr(rule_sys, 'n_replans', 0)} "
                f"temp={n_temp_overrides}{extra} "
                f"wall={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            # Lightweight live snapshot for dashboard (no trajectory CSV).
            try:
                live_path = OUT / f"{sid}_live.json"
                agv_live = []
                for n in names:
                    x, y, p = pose[n]
                    agv_live.append(
                        {
                            "name": n,
                            "x": int(x),
                            "y": int(y),
                            "pitch": int(p) % 360,
                            "loaded": bool(loaded[n]),
                            "dest": dest[n] if loaded[n] else "",
                            "task_id": tid[n] if loaded[n] else "",
                            "approaching": n in assigned,
                        }
                    )
                live = {
                    "scenario_id": sid,
                    "slot": int(slot),
                    "t": int(now),
                    "done": int(done),
                    "total": int(total),
                    "initial_total": int(initial_total),
                    "stream_on": bool(stream_on),
                    "n_streamed": int(n_streamed),
                    "carry": int(len(carrying)),
                    "approach": int(len(assigned)),
                    "pending": int(_queue_pending()),
                    "k": int(base_fleet_busy),
                    "facn_delta": int(facn.delta) if facn is not None else None,
                    "facn_k_tbc": int(facn.k_tbc) if facn is not None else None,
                    "stall": int(stall),
                    "wall_s": round(time.perf_counter() - t0, 1),
                    "lifelong_random": bool(lifelong_random),
                    "lifelong_max_total": (
                        None
                        if lifelong_max_total is None
                        else int(lifelong_max_total)
                    ),
                    "agvs": agv_live,
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                live_path.write_text(
                    json.dumps(live, ensure_ascii=False), encoding="utf-8"
                )
            except Exception:  # noqa: BLE001
                pass
            # Lightweight live snapshot for dashboard (no trajectory CSV).
            try:
                live_path = OUT / f"{sid}_live.json"
                agv_live = []
                for n in names:
                    x, y, p = pose[n]
                    agv_live.append(
                        {
                            "name": n,
                            "x": int(x),
                            "y": int(y),
                            "pitch": int(p) % 360,
                            "loaded": bool(loaded[n]),
                            "dest": dest[n] if loaded[n] else "",
                            "task_id": tid[n] if loaded[n] else "",
                            "approaching": n in assigned,
                        }
                    )
                live = {
                    "scenario_id": sid,
                    "slot": int(slot),
                    "t": int(now),
                    "done": int(done),
                    "total": int(total),
                    "initial_total": int(initial_total),
                    "stream_on": bool(stream_on),
                    "n_streamed": int(n_streamed),
                    "carry": int(len(carrying)),
                    "approach": int(len(assigned)),
                    "pending": int(_queue_pending()),
                    "k": int(base_fleet_busy),
                    "facn_delta": int(facn.delta) if facn is not None else None,
                    "facn_k_tbc": int(facn.k_tbc) if facn is not None else None,
                    "stall": int(stall),
                    "wall_s": round(time.perf_counter() - t0, 1),
                    "lifelong_random": bool(lifelong_random),
                    "lifelong_max_total": (
                        None
                        if lifelong_max_total is None
                        else int(lifelong_max_total)
                    ),
                    "agvs": agv_live,
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                live_path.write_text(
                    json.dumps(live, ensure_ascii=False), encoding="utf-8"
                )
            except Exception:  # noqa: BLE001
                pass

    _try_unload()
    _try_pickup_rise()

    OUT.mkdir(parents=True, exist_ok=True)
    TRAJ.mkdir(parents=True, exist_ok=True)
    _flush_viz(force=True)
    _close_viz()
    traj = TRAJ / f"{sid}_gcm.csv"
    rows: List[dict] = []
    for n in names:
        rows.extend(steps[n])
    def _ts(r: dict) -> int:
        try:
            return int(r.get("timestamp") or 0)
        except (TypeError, ValueError):
            return 0

    rows.sort(key=lambda r: (_ts(r), str(r.get("name") or "")))
    online_iss = {
        "n_collisions": int(online_n_collisions),
        "n_swaps": int(online_n_swaps),
        "n_illegal_motion": int(online_n_illegal_motion),
        "n_hard_wall": int(online_n_hard_wall),
        "n_pickup_unload_dwell": int(online_n_action_dwell),
        "n_fifo_violations": 0,
        "n_display_mismatch": 0,
    }
    online_ok = (
        online_iss["n_collisions"] == 0
        and online_iss["n_swaps"] == 0
        and online_iss["n_illegal_motion"] == 0
        and online_iss["n_hard_wall"] == 0
        and online_iss["n_pickup_unload_dwell"] == 0
    )
    if not skip_traj:
        with traj.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=TRAJ_HEADER)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in TRAJ_HEADER})
        val = validate_trajectory(meta, traj)
        # Never let a broken full-validator import hide online failures.
        if online_ok is False and bool(val.get("ok")):
            val = dict(val)
            val["ok"] = False
            merged = dict(val.get("issues") or {})
            for k, v in online_iss.items():
                merged[k] = max(int(merged.get(k) or 0), int(v))
            val["issues"] = merged
            val["online_override"] = True
    else:
        val = {
            "ok": bool(online_ok),
            "mode": "online",
            "issues": dict(online_iss),
            "skipped_traj": True,
        }
    iss = val.get("issues") or {}
    wall = round(time.perf_counter() - t0, 2)
    sla_stats = urgent_sla.finalize(end_t=int(now))
    rep = {
        "scenario_id": sid,
        "method": "greed_coop_mcts_v1",
        "slot": int(slot),
        "tasks_total": total,
        "tasks_completed": done,
        "completion_ratio": round(done / max(1, total), 4),
        "sim_time": now,
        "wall_seconds": wall,
        "n_urgent": int(sla_stats.get("n_urgent") or 0),
        "n_urgent_done": int(sla_stats.get("n_urgent_done") or 0),
        "n_urgent_timeout": int(sla_stats.get("n_urgent_timeout") or 0),
        "urgent_timeout_rate": float(sla_stats.get("urgent_timeout_rate") or 0.0),
        "urgent_avg_overtime": float(sla_stats.get("urgent_avg_overtime") or 0.0),
        "urgent_sum_overtime": int(sla_stats.get("urgent_sum_overtime") or 0),
        "urgent_max_overtime": int(sla_stats.get("urgent_max_overtime") or 0),
        "trajectory": str(traj),
        "validate_ok": bool(val.get("ok")),
        "validate_summary": format_validation_summary(val),
        "validate_mode": str(val.get("mode") or ("full" if not skip_traj else "online")),
        "n_collisions": int(iss.get("n_collisions") or 0),
        "n_swaps": int(iss.get("n_swaps") or 0),
        "n_illegal_motion": int(iss.get("n_illegal_motion") or 0),
        "n_hard_wall": int(iss.get("n_hard_wall") or 0),
        "n_fifo": int(iss.get("n_fifo_violations") or 0),
        "n_display_mismatch": int(iss.get("n_display_mismatch") or 0),
        "online_n_collisions": int(online_n_collisions),
        "online_n_swaps": int(online_n_swaps),
        "online_n_illegal_motion": int(online_n_illegal_motion),
        "online_n_hard_wall": int(online_n_hard_wall),
        "n_mcts_calls": int(n_mcts_calls),
        "n_xfmr_calls": int(n_xfmr_calls),
        "n_rule_ticks": int(n_rule_ticks),
        "n_glocal_ticks": int(n_glocal_ticks),
        "n_rrsc_ticks": int(n_rrsc_ticks),
        "n_rule_replans": int(getattr(rule_sys, "n_replans", 0) or 0),
        "n_conflict_triggers": int(
            getattr(rule_sys, "n_conflict_triggers", 0) or 0
        ),
        "n_yield_stages": int(getattr(rule_sys, "n_yield_stages", 0) or 0),
        "n_restage": int(
            rh_stats.n_restage
            if (use_glocal or use_rrsc)
            else glocal_stats.n_restage
        ),
        "n_residual": int(glocal_stats.n_residual),
        "n_conflict_alerts": int(glocal_stats.n_conflict_alerts),
        "avg_path_horizon": round(
            rh_stats.avg_committed_horizon()
            if use_glocal
            else glocal_stats.avg_path_horizon(),
            3,
        ),
        "n_window_repairs": int(
            meet_stats.n_window_repairs if use_rrsc else rh_stats.n_window_repairs
        ),
        "n_staging": int(rh_stats.n_staging),
        "avg_committed_horizon": round(rh_stats.avg_committed_horizon(), 3),
        "n_meetings": int(meet_stats.n_meetings),
        "n_gap_yields": int(meet_stats.n_gap_yields),
        "n_corridor_clears": int(meet_stats.n_corridor_clears),
        "n_same_drop_serial": int(meet_stats.n_same_drop_serial),
        "n_adapt_widen": int(meet_stats.n_adapt_widen),
        "n_prog_widen": int(meet_stats.n_prog_widen),
        "n_dest_gates": int(meet_stats.n_dest_gates),
        "n_outward": int(meet_stats.n_outward + progress.n_outward),
        "n_busy_pulse": int(progress.n_busy_pulse),
        "n_idle_hygiene": int(progress.n_idle_hygiene),
        "n_pad_egress": int(progress.n_pad_egress),
        "n_lane_locks": int(getattr(progress, "n_lane_locks", 0) or 0),
        "n_e4_sticky": int(getattr(progress, "n_e4_sticky", 0) or 0),
        "n_focal_altruism": int(altruism.n_focal_applies),
        "n_park_freezes": int(altruism.n_park_freezes),
        "n_bene_switches": int(altruism.n_switches),
        "n_temp_overrides": int(n_temp_overrides),
        "temp_task_counts": dict(temp_counts),
        "traffic_rules": bool(traffic is not None),
        "traffic_map_id": getattr(traffic, "map_id", "") if traffic else "",
        "planner": (
            "mrsc"
            if use_rrsc
            else (
                "glocal_rh"
                if use_glocal
                else (
                    "global_rule_ai"
                    if use_rules
                    else ("transformer_comm" if use_xfmr else "greed_coop_mcts")
                )
            )
        ),
        "policy": (
            "rrsc"
            if use_rrsc
            else (
                "glocal"
                if use_glocal
                else ("rules" if use_rules else ("xfmr" if use_xfmr else "mcts"))
            )
        ),
        "meet_h": int(MEET_H) if use_rrsc else 0,
        "greed_w": float(greed_w),
        "coop_w": float(coop_w),
        "yield_w": float(yield_w),
        "net": bool(net is not None),
        "transformer": bool(use_xfmr),
        "rule_ai": bool(use_rules or use_glocal or use_rrsc),
        "use_rule_net": bool(
            use_rule_net
            and rule_sys is not None
            and bool(getattr(rule_sys, "use_net", False))
        ),
        "glocal": bool(use_glocal),
        "rrsc": bool(use_rrsc),
        "stage_net": bool(asa_stage_net),
        "asa_stage_net": bool(asa_stage_net) if use_rrsc else False,
        "near_pad_deg2": int(near_pad_deg2),
        "n_agents": int(len(names)),
        "n_stage_final": int(
            meet_stats.n_stage_final
            if use_rrsc
            else (getattr(stage_sel, "n_final", 0) or 0)
        ),
        "n_stage_clear": int(
            meet_stats.n_stage_clear
            if use_rrsc
            else (getattr(stage_sel, "n_clear", 0) or 0)
        ),
        "n_stage_approach": int(
            meet_stats.n_stage_approach
            if use_rrsc
            else (getattr(stage_sel, "n_approach", 0) or 0)
        ),
        "n_stage_admit_demote": int(n_stage_admit_demote),
        "avg_parallel_busy": round(
            float(sum_parallel_busy) / float(max(1, n_parallel_samples)), 3
        ),
        "avg_region_occ": round(
            float(sum_region_occ) / float(max(1, n_parallel_samples)), 3
        ),
        "max_fleet_busy": int(max_fleet_busy),
        "base_fleet_busy": int(base_fleet_busy),
        "use_facn": bool(facn is not None),
        "use_serial": bool(use_serial),
        "pure_ctrl": bool(pure_ctrl is not None),
        "serial_net": bool(
            pure_ctrl is not None and getattr(pure_ctrl, "serial_ready", False)
        ),
        "n_serial_ai_allow": int(n_serial_ai_allow),
        "n_serial_ai_veto": int(n_serial_ai_veto),
        "n_serial_ai_force": int(n_serial_ai_force),
        "n_serial_neural": int(
            getattr(getattr(pure_ctrl, "serial", None), "n_neural", 0) or 0
        )
        if pure_ctrl is not None
        else 0,
        "use_pgcp": bool(use_pgcp),
        "use_pgfa": bool(use_pgfa),
        "use_corridor_skill": bool(corridor_ctrl is not None and use_corridor_skill),
        "n_corridor_apply": int(n_corridor_apply),
        "n_corridor_fires": int(getattr(corridor_ctrl, "n_fires", 0) or 0),
        "n_corridor_neural": int(getattr(corridor_ctrl, "n_neural", 0) or 0),
        "use_ai_assign": bool(use_ai_assign),
        "n_ai_assign": int(getattr(ctx, "n_ai_assign", 0) or 0),
        "n_urgent_steal": int(getattr(ctx, "n_urgent_steal", 0) or 0),
        "assign_rl": bool(runtime_assign_policy is not None),
        "n_assign_decisions": int(
            getattr(runtime_assign_policy, "n_decisions", 0) or 0
        )
        if runtime_assign_policy is not None
        else 0,
        "result_tag": str(result_tag or ""),
        "facn_neural": bool(facn is not None and facn.net is not None),
        "facn_delta": int(getattr(facn, "delta", 0) or 0),
        "n_facn_updates": int(getattr(facn, "n_updates", 0) or 0),
        "n_facn_phase_updates": int(getattr(facn, "n_phase_updates", 0) or 0),
        "n_facn_neural": int(getattr(facn, "n_neural", 0) or 0),
        "n_facn_recoveries": int(getattr(facn, "n_recoveries", 0) or 0),
        "facn_phased": bool(getattr(facn, "phased", False)),
        "lifelong_random": bool(lifelong_random),
        "initial_tasks": int(initial_total),
        "n_streamed_tasks": int(n_streamed),
        "tasks_offered": int(total),
        "lifelong_random": bool(lifelong_random),
        "initial_tasks": int(initial_total),
        "n_streamed_tasks": int(n_streamed),
        "tasks_offered": int(total),
        "use_cgpn": bool(
            use_cgpn
            and stage_sel is not None
            and getattr(stage_sel, "cgpn", None) is not None
        ),
        "n_cgpn_priority": int(getattr(stage_sel, "n_cgpn_priority", 0) or 0),
    }
    (OUT / f"{sid}_gcm.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if _serial_rec_on and serial_record:
        rec_path = OUT / "serial_teacher" / f"{sid}_serial_rec.json"
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        # Sparse OFF samples: mid-episode parallel ticks (balance BC).
        off_n = max(4, len(serial_record) // 2)
        try:
            from greed_coop_mcts.fleet_ctrl_obs import build_ctrl_obs as _bco

            for _ in range(off_n):
                serial_record.append(
                    {
                        "obs": _bco(
                            done=max(0, int(done) // 2),
                            total=max(1, int(total)),
                            n_urgent_pending=0,
                            n_urgent_inflight=0,
                            n_carry=max(1, len(names) // 3),
                            n_approach=max(1, len(names) // 4),
                            n_agents=len(names),
                            stall=20,
                            wall_frac_left=0.7,
                            near_pad_deg2=int(near_pad_deg2),
                            dense_maze=bool(dense_maze),
                            busy_ratio=0.5,
                            k_cur=int(max_fleet_busy),
                            k_tbc=int(max_fleet_busy),
                            serial_on=False,
                            ticks_since_progress=20,
                            claim_hunger=0,
                        ).tolist(),
                        "label": 0,
                        "reason": "off_prior",
                        "t": -1,
                        "done": int(done),
                        "total": int(total),
                    }
                )
        except Exception:  # noqa: BLE001
            pass
        rec_path.write_text(
            json.dumps(
                {"slot": int(slot), "sid": sid, "steps": serial_record},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(
            f"[greed_coop] serial_record n={len(serial_record)} -> {rec_path}",
            flush=True,
        )
    print(
        f"[greed_coop] done={done}/{total} sim={now} wall={wall}s "
        f"valid={rep['validate_ok']} mcts={n_mcts_calls} {rep['validate_summary']}",
        flush=True,
    )
    if midgame_pol is not None:
        if hasattr(midgame_pol, "finalize_episode"):
            _busy = set(carrying) | set(assigned)
            _sum_manh = 0.0
            for _n in _busy:
                _c = pose[_n][:2]
                _g = true_goals.get(_n, _c)
                _sum_manh += float(abs(_c[0] - _g[0]) + abs(_c[1] - _g[1]))
            midgame_pol.finalize_episode(
                int(now),
                {
                    "done": int(done),
                    "stall": int(stall),
                    "sum_manh_busy": float(_sum_manh),
                    "sum_streak": float(
                        sum(int(blocked_streak.get(n, 0)) for n in names)
                    ),
                },
                full100=bool(done >= total and total > 0),
            )
        rep["midgame"] = True
        rep["n_midgame_steps"] = int(
            len(getattr(midgame_pol.rollout, "steps", []) or [])
        )
        rep["n_midgame_meets"] = int(
            len(getattr(midgame_pol, "meeting_log", []) or [])
        )
        rep["_midgame_policy"] = midgame_pol
    if facn is not None and getattr(facn, "record", False):
        rep["n_facn_steps"] = int(len(getattr(facn, "rollout", []) or []))
        rep["_facn_ctrl"] = facn
    return rep


solve_standalone = solve  # alias


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(
        description="Meeting-RH / RRSC lifelong MAPD (StageNet + FACN-K)"
    )
    ap.add_argument("--slot", type=int, required=True)
    ap.add_argument("--wall-timeout", type=float, default=1800.0)
    ap.add_argument("--max-sim-time", type=int, default=200000)
    ap.add_argument("--sims", type=int, default=24)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument(
        "--greed",
        type=float,
        default=0.55,
        help="weight on personal progress (greed)",
    )
    ap.add_argument(
        "--coop",
        type=float,
        default=0.35,
        help="weight on conflict penalty (cooperation)",
    )
    ap.add_argument(
        "--yield-w",
        type=float,
        default=0.10,
        help="weight on soft yield bonus when blocking a closer agent",
    )
    ap.add_argument(
        "--no-traffic-rules",
        action="store_true",
        help="disable frequency-learned traffic rules / temp tasks",
    )
    ap.add_argument(
        "--policy",
        type=str,
        default="rrsc",
        choices=["rrsc", "auto", "glocal", "rules", "xfmr", "mcts"],
        help="default rrsc: road-rights→StageNet→admit→greedy; glocal/rules/xfmr/mcts",
    )
    ap.add_argument(
        "--stage-net",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="StageNet neural staging (default OFF; teacher staging still on in RRSC)",
    )
    ap.add_argument(
        "--force-stage-net",
        action="store_true",
        help="force StageNet on and bypass Adaptive Stage Authority",
    )
    ap.add_argument(
        "--rule-net",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="opt-in GlobalRuleNet (default off: goal-flow teacher only)",
    )
    ap.add_argument(
        "--cgpn",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="ASDCR residual (opt-in; floods≥4 skipped; may hurt some maps)",
    )
    ap.add_argument(
        "--facn",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="FACN fleet concurrency net (default on; teacher if no ckpt)",
    )
    ap.add_argument(
        "--serial",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="legal serial recovery (default on; --no-serial to disable)",
    )
    ap.add_argument(
        "--downgrade",
        type=str,
        default="",
        help=(
            "comma list of modules to turn OFF for ablation: "
            "facn,serial,stagenet,pgcp,pgfa "
            "(same as GREED_DOWNGRADE=…; e.g. --downgrade facn)"
        ),
    )
    ap.add_argument(
        "--force-fleet-cap",
        type=int,
        default=None,
        help="oracle: hard-set max concurrent busy (disables FACN)",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="cpu recommended for deterministic SH01-20 (cuda can inflate sim)",
    )
    ap.add_argument(
        "--lifelong-random",
        action="store_true",
        help="after seed CSV tasks finish, keep spawning random station→dest tasks",
    )
    ap.add_argument("--lifelong-seed", type=int, default=0)
    ap.add_argument("--lifelong-batch", type=int, default=24)
    ap.add_argument("--lifelong-low-water", type=int, default=8)
    ap.add_argument(
        "--lifelong-max-total",
        type=int,
        default=None,
        help="stop offering new tasks once total offered reaches this (seed+stream)",
    )
    ap.add_argument(
        "--task-csv",
        type=str,
        default="",
        help="override task CSV path (e.g. 400-task seed for lifelong)",
    )
    args = ap.parse_args()
    device = args.device
    if device == "auto":
        device = "cpu"
    use_cgpn = bool(args.cgpn)
    solve(
        int(args.slot),
        task_csv=(Path(args.task_csv) if str(args.task_csv).strip() else None),
        wall_timeout=float(args.wall_timeout),
        max_sim_time=int(args.max_sim_time),
        num_simulations=int(args.sims),
        k_proximal=int(args.k),
        greed_w=float(args.greed),
        coop_w=float(args.coop),
        yield_w=float(args.yield_w),
        use_traffic_rules=not bool(args.no_traffic_rules),
        policy=str(args.policy),
        use_stage_net=bool(args.stage_net) or bool(args.force_stage_net),
        force_stage_net=bool(args.force_stage_net),
        use_rule_net=bool(args.rule_net),
        use_cgpn=use_cgpn,
        use_facn=bool(args.facn),
        use_serial=bool(args.serial),
        use_corridor_skill=False,
        downgrade=str(args.downgrade or ""),
        force_fleet_cap=(
            None
            if args.force_fleet_cap is None
            else int(args.force_fleet_cap)
        ),
        device=device,
        lifelong_random=bool(args.lifelong_random),
        lifelong_seed=int(args.lifelong_seed),
        lifelong_batch=int(args.lifelong_batch),
        lifelong_low_water=int(args.lifelong_low_water),
        lifelong_max_total=(
            None
            if args.lifelong_max_total is None
            else int(args.lifelong_max_total)
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
