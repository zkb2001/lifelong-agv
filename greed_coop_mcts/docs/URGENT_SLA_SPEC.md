# Urgent / SLA Spec

Status: implemented in `urgent_tasks.py`; wired through `mapd_shell.claim`, `stage_net.teacher_priority`, `task_assign`, `facn_net` (v1_2 dyn feats), and `solve` result metrics.

## 1. Goal

Prefer **Urgent** tasks and tighten priority as SLA slack shrinks, without changing the Normal-task CSV schema or breaking SH/SYN benches that are all-Normal.

## 2. Task schema

CSV columns (unchanged):

```
task_id, start_point, end_point, priority, remaining_time
```

| Field | Rule |
|---|---|
| `priority` | `Normal` \| `Urgent` (case-insensitive) |
| `remaining_time` | int ticks budget from **release**, or `None` / empty |

Deadline: `release_t + remaining_time`. Seed CSV tasks register at `release_t=0`; lifelong spawns register at spawn tick.

## 3. Behavior ladder

```text
① Claim promote     pick_claim_task: first Urgent in station queue (else FIFO)
② Station sort      claim_sort_key: Urgent → tighter slack → station id
③ Fleet slack       pending Urgent → max_assigned + 1 (non-serial)
④ Steal             task_assign.steal_assignee_for_urgent (Normal → Urgent)
⑤ Meeting priority  teacher_priority += priority_boost(…)
⑥ FACN dyn          urgent_pending / urgent_inflight into FacnController
⑦ Metrics           UrgentSLATracker → timeout rate / overtime in result
```

Flag: `GREED_URGENT_PROMOTE` default **ON** (`0`/`off` disables promote only; boost/tracker still available).

## 4. `priority_boost` (additive)

For Urgent carriers / assignees only:

| Condition | Boost |
|---|---|
| Base | `+8e5` |
| No `remaining_time` | base only |
| Past deadline (`slack < 0`) | `+1.2e6 + 2e3·min(500, −slack)` |
| In-budget pressure | `+5e5 · (1 − slack/RT)` |
| Near-miss `slack ≤ 80` | `+3e5 · (1 − slack/80)` |
| ETA miss (`eta > slack`) | `+4e5 + 1e3·min(400, miss)` |

Hook: `stage_net.teacher_priority` → Meeting-RH / StageNet ordering.

## 5. Data paths

| Path | Use |
|---|---|
| Seed CSV with Urgent rows | production / SLA eval |
| `inject_urgent_csv` / `inject_urgent_into_rows` | offline label injection |
| Lifelong spawn | ~12% Urgent with RT ∈ [120, 400] (`solve._maybe_refill_lifelong`) |

All-Normal SH01–40 / SYN 10k benches remain valid; Urgent logic is idle when no Urgent rows exist.

## 6. Acceptance (SLA eval)

When running Urgent-injected or lifelong streams, report via `UrgentSLATracker.finalize()`:

- `n_urgent`, completed, timed-out
- mean / max overtime for late completes
- steal count (`ctx.n_urgent_steal`)

Must still keep trajectory **VALID** and must not disable serial/FACN hard constraints.

## 7. Non-goals

- Do not invent a second priority enum beyond Normal/Urgent.
- Do not change station landmark / no-step rules for Urgent.
- Do not bypass serial K=1 when serial_mode is active (Urgent only gets claim/priority preference).
