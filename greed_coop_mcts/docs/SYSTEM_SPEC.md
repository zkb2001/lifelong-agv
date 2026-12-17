# System Spec — Meeting-RH / RRSC MAPD

Status: **production path** = `python -m greed_coop_mcts --slot N` → `solve.solve()`.
Code layout after extraction: orchestrator in `solve.py`; shell / recovery / serial geometry in dedicated modules sharing `SolveCtx`.

## 1. Goal

Finish lifelong / batch MAPD (default 100 tasks) under VALID trajectories, without treating wall/sim lengthening as the primary fix. Dense corridors escalate through the recovery ladder (see `SOLVE_RECOVERY_SPEC.md`).

## 2. Default stack (ON / OFF)

| Module | Default | Notes |
|---|---|---|
| Policy `rrsc` (Meeting-RH) | **ON** | `--policy rrsc` / `auto` |
| Traffic rules | **ON** | `--no-traffic-rules` |
| FACN-K | **ON** | `--no-facn` / `GREED_DOWNGRADE=facn` |
| Legal serial recovery | **ON** | `--no-serial` / `GREED_DOWNGRADE=serial` |
| PGCP / PGFA | **ON** | no CLI; `GREED_DOWNGRADE=pgcp,pgfa` |
| AI assign | **ON** | `GREED_AI_ASSIGN=0` |
| StageNet **neural** | **OFF** | teacher staging still on; `--stage-net` / ASA may enable |
| RuleNet / CGPN | **OFF** | opt-in only |
| Urgent promote | **ON** | `GREED_URGENT_PROMOTE` (see `URGENT_SLA_SPEC.md`) |

Ablation tokens (`ablation_switches.py`): `facn | serial | stagenet | pgcp | pgfa`.

Paper shorthand “StageNet + FACN-K” means: FACN neural on; StageNet **teacher** staging on; StageNet **weights** off unless flagged.

AI dual-KPI path (assign pure + Serial/FACN/Stage): see `PURE_CTRL_SPEC.md` (`GREED_PURE_CTRL`, dual−10 / dual−20).

## 3. Hard constraints (do not loosen)

| Constraint | Rule |
|---|---|
| Station centers | Never traversable (`blocked = move_blocked = walls ∪ stations`, ghost border sealed) |
| Legal arena | Competition coords `[1,20]`; `x=0/y=0` sealed |
| Trajectory | Every tick audited VALID (no OOB / hard wall / collision / swap / turn+move) |
| LTH | Last-task hold / rem-gated endgame; do not raise as primary fix |
| `unlock_gated` | `¬lifelong ∧ n≤9 ∧ near_pad_deg2≥100 ∧ ¬extreme_pack` → soft-only unlock |
| Serial motions | Legal single steps only (no teleport) |
| Geometry | Exactly one of Q5 mono-lane / Q6 deadend-tube owns a serial tick |

## 4. Map epoch constants

Computed once at solve start (`solve.py`):

```
extreme_pack  := pack ≥ 150
is_synth      := sid SYN* or slot ≥ 10000
serial_pack   := pack ≥ 100 (synth) / ≥ 110 (SH)
dense_maze    := serial_pack ∨ near-pad labyrinth heuristics
unlock_gated  := ¬lifelong ∧ n≤9 ∧ near≥100 ∧ ¬extreme_pack
```

`pack` = interior blocked cells on the 20×20 road. Override denseness via `GREED_DENSE_MAZE`.

## 5. Per-tick pipeline

Owner of each step (main loop in `solve.py`):

```text
lifelong refill                         solve
escape TTL / lead elect / mid-park      solve (+ serial helpers)
endgame / watchdog → serial ON          serial_geometry.enter_serial_fleet
sticky ban-drain rotate                 serial_geometry.sticky_force_rotate_pick
── claim                                mapd_shell.claim
── pickup dwell                         mapd_shell.try_pickup_rise
── unload                               mapd_shell.try_unload
pad force_stay / stall escape           solve / mapd_shell.assign_escape
── recovery ladder                      recovery.tick_recovery
── goals + PGCP                         mapd_shell.goals_and_priority (+ pgcp)
── desired:
     serial  → serial_geometry.maybe_serial_desired
     else    → meeting_rh.run_meeting | follow_contract_step
               (+ local yield / PGFA / idle hygiene)
── apply                                mapd_shell.apply_desired
commit advance / audit / stall exit     glocal_rh + solve + serial_geometry.exit_*
```

Shared mutable bag: `solve_ctx.SolveCtx` (`_sync_ctx` / `_load_ctx` around extracted calls).

## 6. Module map

| File | Role |
|---|---|
| `solve.py` | Scenario load, map class, FACN attach, tick orchestration, CLI, VALID audit |
| `solve_ctx.py` | `SolveCtx` runtime bag |
| `mapd_shell.py` | claim / goals / pickup / unload / apply / evacuate / release |
| `recovery.py` | soft unlock, AI unblock, A3 geom handoff, stall→serial |
| `serial_geometry.py` | serial enter/exit, LTH/endgame, Q5/Q6, path0 clear, sticky escalate |
| `grid_util.py` | cells, BFS path cells, env flags, pad helpers |
| `meeting_rh.py` | Meeting-RH meeting + contract follow |
| `rule_system.py` / `rule_obs.py` / `rule_net.py` | road-rights / goal-flow (+ optional RuleNet) |
| `local_agent.py` | priority-stack local steps / yield pockets |
| `stage_net.py` / `stage_protocol.py` | StageSelector + contracts / roles |
| `facn_net.py` | absolute-K fleet concurrency controller |
| `pgcp.py` | contested dest, pad egress, busy pulse, throat caps |
| `global_altruism.py` | PGFA |
| `region_admit.py` | soft tile-region caps on FINAL goals |
| `urgent_tasks.py` | Urgent/SLA helpers + tracker |
| `task_assign.py` | AI claim + Urgent steal |
| `livelock_ai.py` | detector + `plan_unblock` |
| `motion.py` | BFS fields / turn-aware next |
| `validate.py` | post-run trajectory validation |
| `ablation_switches.py` | downgrade parsing / result tags |

## 7. Checkpoints

Under `greed_coop_mcts/checkpoints/`:

| File | When |
|---|---|
| `facn_k_v1_2.pt` | **default** FACN (fallback → `v1_1` → `v1`) |
| `stage_selector_v1.pt` | only if StageNet neural enabled |

Override: `GREED_FACN_CKPT=<path>`.

## 8. Key env knobs

| Env | Default | Role |
|---|---|---|
| `GREED_LIVELOCK_MODE` | `full` | forced `off` under `unlock_gated` |
| `GREED_FACN_PHASED` | `1` | progress-stage K retarget |
| `GREED_DOWNGRADE` | empty | leave-one-out modules |
| `GREED_SKIP_TRAJ` | off | keep latest pose only (bench) |
| Geometry flags | ON | `GREED_MONO_LANE`, `GREED_DEADEND_TUBE`, `GREED_MID_THROAT`, `GREED_MID_CORRIDOR_SHOVE`, `GREED_STICKY_FORCE_ROTATE`, `GREED_EARLY_RIM_HOSTAGE`, `GREED_MID_PACK_ESCALATE`, … |

## 9. Acceptance / reproduced numbers

Source of truth: `docs/paper/README.md` + result JSON under `results/`.

| Suite | Claim |
|---|---|
| SH01–40 | 40/40 VALID; avg_sim **1786.2**; avg_wall **13.0s** (`sh01_40_post_refactor_summary.json`) |
| SH01–20 slice | avg_sim **2404**; avg_wall **15.4s** (SH17 dominates) |
| SYN 10k | full100 **9984/10000**; hard **3317/3333**; easy/mid 100% |
| SYN tiers (n=30/tier) | ECBS hard 1/30, Hier 3/30; RRSC 30/30 same sample |
| FACN LOO (SYN) | full vs no_facn ALL sim **1864.5 vs 1930.4** (−3.4%) |

## 10. Non-goals

- Do not reintroduce CGPN/RuleNet/Transformer as default.
- Do not add Q7+ geometry protocols.
- Do not raise wall/sim caps as the primary completion fix.
- Do not maintain deleted trackers (`_solve_track.py`) or write-only `serial_hold`.
