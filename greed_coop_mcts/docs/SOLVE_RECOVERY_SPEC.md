# Solve Recovery Stack Spec

Status: **implemented** across `recovery.py` (soft unlock / handoff / stall→serial) + `serial_geometry.py` (serial fleet, Q5/Q6, path0, sticky) + `mapd_shell.py` (evacuate / release); orchestrated from `solve.py`. A4 smoke not fully green (SYN_19347 / intermittent 16491 regressions under Q5↔Q6 arbitration).

## 1. Goal

Finish 100 tasks under hard MAPD constraints without treating wall/sim lengthening as the primary fix. When parallel RRSC livelocks in dense corridors, escalate through a **single recovery ladder**: soft unlock → serial mode → one geometry policy → path[0] clear → sticky escalate.

## 2. Hard constraints (do not loosen)

| Constraint | Rule |
|---|---|
| Station centers | Never traversable (`move_blocked = walls ∪ stations`) |
| LTH (last-task hold) | `rem≤2` Manh·ban / fallback thresholds unchanged |
| `unlock_gated` entry | `n≤9 ∧ near_pad_deg2≥100 ∧ ¬extreme_pack`; do not widen entry |
| Primary fix | Not “raise wall_timeout / max_sim_time” |
| Trajectory | Motions must stay VALID (no illegal step / swap / hard wall) |

## 3. Map classification (epoch constants)

Computed once at solve start:

```
extreme_pack  := pack ≥ 150
is_synth      := sid SYN* or slot ≥ 10000
serial_pack   := pack ≥ 100 (synth) / ≥ 110 (SH)
dense_maze    := serial_pack ∨ near-pad labyrinth heuristics
unlock_gated  := ¬lifelong ∧ n≤9 ∧ near≥100 ∧ ¬extreme_pack
                 → forces livelock_mode=off (soft-only unlock)
```

`pack` = interior blocked cells on the 20×20 road.

## 4. Recovery ladder (per tick, serial-active path)

```text
[parallel RRSC / rules]
        │ stall / AI livelock
        ▼
① Soft unlock (corridor-unlock / AI detect)     recovery.tick_recovery
        │ released=0 streak (unlock_gated) → geom_handoff
        ▼
② Serial mode ON (fleet K=1, elect lead)         serial_geometry.enter_serial_fleet
        ▼
③ Geometry policy  (exactly one)                 serial_geometry.maybe_serial_desired
        ├─ Q6 deadend-tube   if _dead_end
        └─ Q5 mono-lane      elif _mono_lane
        ▼
④ Path[0] clear   (_clear_path0_blocker / _peel_mid_path0)
        ▼
⑤ Sticky escalate  (fuse → force-rotate → exhaust ban)
```

Target shape: **unlock (soft) → serial → single geometry → single path0 clear → sticky**. Do not add Q7/Q8/Q9 as new control protocols.

## 5. Layer specs

### 5.1 Soft unlock — `recovery.tick_recovery`

- **Normal:** stall≥300 (or AI detect); release approachers + evacuate / `livelock_ai.plan_unblock`; `claim_freeze` ~70–80.
- **`unlock_gated` (SH17-class):** higher soft thresholds (550/800 … rem-scaled); freeze≈8; no AI detect.
- **A3 geom handoff:** if soft unlock fires with `released=0` three times:
  - set `geom_handoff_until = now + (4000 if rem≤5 else 1200)`
  - freeze=0 this pulse; skip soft while handoff active; force serial enter when allowed
  - does **not** change `unlock_gated` entry predicates

### 5.2 Serial mode — `serial_geometry.enter/exit_serial_fleet`

- Enter on long stall / unlock-no-progress / handoff / endgame / watchdog (`solve` + recovery).
- `base_fleet_busy = max_fleet_busy = 1`; walls-only nav refresh (`force_nav_walls_only`).
- One `serial_lead` among carriers (BFS-reach then Manh); others drain/park/escape.
- Exit via progress, mid-pack fuse/escalate, early-rim hostage, sticky-rotate exhaust, endgame-unstuck.

### 5.3 Geometry policy (Q5 / Q6) — XOR — `maybe_serial_desired`

Detect on lead approach each serial tick. **One owner:**

```
through_mono := mono_geom ∧ lane_set ∧ max_run ≥ 3
cul_ok       := pad_deg≤1
             ∨ (pad_deg≤2 ∧ ¬branch ∧ single approach ∧ pocket ∧ grown≥2)
             ∨ (pad_deg≤2 ∧ ¬branch ∧ max_no_lat≥2 ∧ grown≥3)
dead_end     := dense/serial ∧ cul_ok ∧ ¬through_mono
mono_lane    := mono_geom ∧ lane_set ∧ ¬dead_end
```

`pad_has_branch` (**A1**): deg≥3 pad neighbor, or ≥2 non-colinear **true-open** exits. Pocket/corridor-continuation (SYN_10603 `(6,2)`) is not a branch.

No tip-growth / short_cul / path_len patch stack.

**Q6:** rim-ward unpack, chain-swap allowed. **Q5:** only lead in 1-wide lane; ban lead-swap on through mono.

### 5.4 Path[0] clear (unified) — inside `serial_geometry`

- `_serial_shove_blocker(blk, tag, allow_lead_swap=?)` — local step off `keep_path`.
- `_clear_path0_blocker(blk, tag, *, allow_lead_swap, peel_carriers)` — single entry for endgame / mid / last-two / sticky-rim / deadend fallback.
- `_peel_mid_path0` — idle or same-dest peel; shared by mid-corridor + tube-squat mid-hold.
- Mid peel **skips** when `_mono_lane` (do not overwrite Q5 desired).
- **A2:** `_mid_serial_throat_ok` = `(is_synth ∨ unlock_gated ∨ dense_maze) ∧ (dense∨serial_pack) ∧ serial ∧ ¬endgame ∧ ¬lifelong`.

### 5.5 Sticky / rim / escalate (shared predicates)

- Mid-pack fuse → sticky ban → `sticky_force_rotate_pick` (shared ban-drain + in-serial).
- `early_rim_pred(since, …)` / `mid_pack_esc_pred(…)` shared by tube-squat and watchdogs (`require_rim` for rim-watchdog).
- Exhaust (≥3 rotates) → column evacuate + mid ban + serial OFF.

## 6. Feature flags (default ON unless noted)

`GREED_MONO_LANE`, `GREED_DEADEND_TUBE`, `GREED_MID_THROAT`, `GREED_MID_CORRIDOR_SHOVE`, `GREED_MID_SAME_DEST_PEEL`, `GREED_STICKY_FORCE_ROTATE`, `GREED_EARLY_RIM_HOSTAGE`, `GREED_MID_PACK_ESCALATE`, `GREED_UNLOCK_PACK_STICKY`, …

Ablation: set env to `0`/`off`. Whole serial stack: `--no-serial` / `GREED_DOWNGRADE=serial`.

## 7. Acceptance (A4)

Must reach `done=100` and `validate_ok` under wall≈700 / sim≤80k:

- Residual VI targets: **SH17**, **SYN_10603**
- Regression: **SH01/03/08**, **SYN_16491/18812/19347**

Smoke: `greed_coop_mcts/results/_smoke_recovery_a4.py` (or `_smoke_a4_core.py`). Prefer ≤2 workers (wall is real-time).

## 8. Module ownership (post-extraction)

| Layer | Module |
|---|---|
| Soft unlock / AI / A3 handoff / stall→serial pulse | `recovery.tick_recovery` |
| Serial enter/exit, LTH/endgame, Q5/Q6, path0, sticky | `serial_geometry.*` |
| Evacuate / release approachers / claim freeze consumers | `mapd_shell.*` |
| Lead elect, watchdog ON, meeting branch, apply order | `solve.py` (still) |
| Shared state | `solve_ctx.SolveCtx` |

## 9. Non-goals

- Do not merge mono↔deadend **motion** strategies (only XOR who owns the tick).
- Do not raise LTH / unlock entry thresholds as the fix.
- Do not maintain `_solve_track.py` (removed).
- `serial_hold` removed (write-only dead state).

## 10. Slimming notes

Removed: rim-tip growth, `_short_cul` multi-gate, mid-peel during Q5/Q6, tube-squat duplicate path0 peel, handoff-lowered mid stuck gates. Keep A1 branch, A2 mid-throat gate, A3 geom handoff, unified `_clear_path0_blocker`.
