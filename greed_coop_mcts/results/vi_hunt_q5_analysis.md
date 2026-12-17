# VI Residual 2 — Post-Q5 Deep Analysis

## 0. Context

- Q5 mono-lane landed; `19347` cleared
- Residual: `16491`, `18812` → **cleared by Q6** (axis-aligned dead-end shaft unpack + Q7 ban decay)
- Smoke: `16491/18812/19347` all 100 under wall=700
- Diag wall=700 sim=80000; throat audit in `_audit_rim_throat.py`

## 1. Per-map (post-Q5 diag)

### `SYN_16491` — stop=sim @21

- done=21/100 rem=79 sim=80000 wall≈498s
- sticky1=8 force_rot=3 exhaust=1 swap=8 mono_evac=83 shove=211 corridor=15
- longest_plateau: **done=21 for Δt≈60k ticks**, sticky up→8, **zero advance**
- All late leads share **goal=(13,4)**; lead_y mostly **y=1**; path=1..3; stuck=50..98
- Persistent `nxt=Sunstreaker` sitting in the column
- corridor-unlock soft spam with **released=0**
- sticky_epochs after done=21: all `advanced=false`

### `SYN_18812` — stop=sim @72

- done=72/100 rem=28 sim=80000 wall≈580s
- sticky1=7 force_rot=15 exhaust=5 swap=10 mono_evac=4 shove=270 corridor=66
- Stairs progress (sticky often advances, slowly) then hard jam at 72
- All late leads share **goal=(12,3)**; lead on **(12,1)/(12,2)**; path=1..2; stuck=50..99
- `nxt` rotates Megatron/Ironhide/Ratchet — tube never empties
- corridor-unlock **66×**, still released=0 at end

## 2. Geometry smoking gun — dead-end dropoff tubes

### 16491 → pad (13,4) for station Suzhou (12,4)

```
y\x   12      13      14
1    free    free    WALL     ← only lateral exit: (13,1)↔(12,1)
2    WALL    free    WALL     ← no lateral
3    WALL    free    WALL     ← no lateral
4    STATION free    WALL     ← pad (13,4); only side pocket (13,5)
5    WALL    free    WALL     ← deg=1 dead pocket
6    WALL    WALL    WALL
```

Path rim→pad: `(13,1)-(13,2)-(13,3)-(13,4)` — pure 1-wide vertical tube.
Hole set = `{(12,1), (13,5)}` only. Mid-tube has **zero** lateral cells for swap-retreat.

### 18812 → pad (12,3) for station Hangzhou (12,4)

```
y\x   11      12      13
1    free    free    free     ← laterals only at rim
2    WALL    free    WALL
3    WALL    free    WALL     ← pad deg=1! only exits via (12,2)
4    WALL    STATION WALL
5    WALL    WALL    WALL
```

Path: `(12,1)-(12,2)-(12,3)`. Pad is a **cul-de-sac**. Anyone on the pad can leave only by reversing through whoever is behind them.

## 3. Why current tools fail

| Tool | What it tries | Why it dies on these tubes |
|---|---|---|
| **Q5 mono reverse-evac** | push intruders away from `lead_goal` (`max manh`) | In a dead-end, “away from goal” = **deeper into the pocket** `(13,5)` / stay on pad. Makes squat worse. |
| **Q5 no-swap-into-lead** | prevent tube oscillation | Here swap/chain-retreat is the **only** legal unpack. Ban freezes the stalemate. |
| **swap-retreat / shove** | peel path[0] to lateral | Mid-tube laterals = ∅; only rim laterals exist. |
| **`_evacuate_pad_sitter`** | step sitter off pad | 16491: only free neighbor often `(13,5)` pocket. 18812: pad deg=1 → neighbor is lead’s cell → opts empty. |
| **lead-retreat chain** | lead backs up so sitter can enter vacated cell | Q5 later overwrites: path[0] blocked → force lead stay + shove; undoes retreat. |
| **sticky upgrade** | longer ban on same done | 16491 up→8 ⇒ ban=5000 forever ⇒ less serial time while geometry stays jammed. |
| **corridor-unlock soft** | freeze / escape | released=0; does not synthesize a hole that does not exist. |
| **force-rotate** | change lead identity | New lead still targets same dead-end pad; `nxt` still in column. |

**Root cause (one line):** residual VI is not “generic mono-lane congestion” — it is **dead-end dropoff approach tubes** where Q5’s reverse+no-swap policy and pad-sitter logic have no legal exit cell, so lead↔blocker livelock until sim/wall dies.

## 4. What still works / doesn’t need touch

- Station no-step, LTH / unlock_gated / endgame hold thresholds — keep
- Q5 still correct for **through** corridors (cleared 19347)
- Early sticky `done<70` already covers mid band (Q0 partially present)

## 5. Next fixes (gated `is_synth ∧ dense`; do not loosen endgame/LTH/unlock)

### Q6 — Dead-end tube protocol (primary)

Detect: lead_goal free-deg≤1 **or** ≥2 consecutive path cells with no off-path free neighbor (except rim).

When armed and path blocked / since_unload≥N:

1. **Lead retreats first** to rim lateral (`(12,1)` / `(11,1)|(13,1)`), not hold+shove
2. **Ordered reverse cascade**: deepest agent in tube walks out toward rim (minimize manh-to-rim / prefer off-tube), one step/tick
3. **Allow temporary lead↔blocker chain-swap** inside dead-end only (override Q5 no-swap)
4. Once tube empty of non-lead, lead re-enters alone; freeze others from re-entering column

Do **not** use `max manh(goal)` reverse inside dead-end — use **toward rim exit**.

### Q7 — Ban decay on sticky upgrade (was Q3)

`ban = max(1200, 2500 - 400*up)` while done unchanged — stop 16491’s up=8 / ban=5000 serial starvation.

### Q8 — Dead-end pad lead deprioritize (was Q4 variant)

Under sticky: if chosen lead’s pad is deg≤1 and column occupied by non-lead, skip to next carrier with open approach (or park that lead and clear tube first).

### Q9 — Pocket eject

Any non-lead on deg=1 pocket past pad (`(13,5)` on 16491) → force toward rim immediately (even during ban-drain).

## 6. Expected effect

- 16491: break the 60k-tick done=21 plateau by unpacking Suzhou column
- 18812: clear Hangzhou cul-de-sac so rem=28 can finish after sticky stairs
- 19347 / through-corridor maps: Q5 path unchanged if Q6 is dead-end-gated

## 7. Regression set

`16491, 18812, 19347, 12955, 19790, 16620, 19951, 14228` + hunt stop@10
