# VI Remaining 3 — Deep Analysis (post P0–P3)

## 0. Context

- P0 early sticky / P1 swap-retreat / P2 ban-drain rotate / P3 last-two already landed
- `12955` fixed; residual: `16491`, `18812`, `19347`
- Diag wall=500; PNGs under `results/SYN_*.png`

## 1. Per-map

### `SYN_16491` — `sticky_plateau_early`

- done=11/100 rem=89 sim=37344 wall=500.02s
- sticky=4 force_rot=3 swap=0 exhaust=1 livelock_ai=327
- dense: `[greed_coop] livelock_mode=full unlock_gated=0 dense_maze=1 pack=154 near_pad_deg2=74 n=12`
- ON `{'stall': 6, 'watchdog': 4}` OFF `{'mid-pack-escalate': 17}`
- done_hist: `[7, 8, 9, 10, 11]`
- plateau_tail: `[{'t': 11650, 'pack': 154, 'hits': 2, 'sticky': 1, 'up': 0, 'done': 11}, {'t': 17500, 'pack': 154, 'hits': 3, 'sticky': 1, 'up': 2, 'done': 11}, {'t': 25800, 'pack': 154, 'hits': 4, 'sticky': 1, 'up': 3, 'done': 11}, {'t': 34050, 'pack': 154, 'hits': 5, 'sticky': 1, 'up': 4, 'done': 11}]`
- lead_geom: `[{'lead': 'Ironhide', 'pos': '10, 1', 'goal': '13, 4', 'path': 6, 'stuck': 48, 'since': 477, 'nxt': 'Ratchet', 'done': 11}, {'lead': 'Ironhide', 'pos': '7, 1', 'goal': '13, 4', 'path': 9, 'stuck': 42, 'since': 251, 'nxt': 'None', 'done': 11}, {'lead': 'Ironhide', 'pos': '11, 1', 'goal': '13, 4', 'path': 5, 'stuck': 50, 'since': 751, 'nxt': 'Ratchet', 'done': 11}]`

### `SYN_18812` — `sticky_plateau_early`

- done=47/100 rem=53 sim=35248 wall=500.05s
- sticky=4 force_rot=9 swap=1 exhaust=3 livelock_ai=251
- dense: `[greed_coop] livelock_mode=full unlock_gated=0 dense_maze=1 pack=131 near_pad_deg2=74 n=14`
- ON `{'stall': 9, 'watchdog': 6}` OFF `{'mid-pack-escalate': 18}`
- done_hist: `[5, 9, 17, 29, 37, 43, 45, 47]`
- plateau_tail: `[{'t': 10300, 'pack': 131, 'hits': 2, 'sticky': 1, 'up': 0, 'done': 17}, {'t': 16000, 'pack': 131, 'hits': 3, 'sticky': 1, 'up': 0, 'done': 37}, {'t': 21700, 'pack': 131, 'hits': 4, 'sticky': 1, 'up': 2, 'done': 37}, {'t': 30450, 'pack': 131, 'hits': 5, 'sticky': 1, 'up': 0, 'done': 47}]`
- lead_geom: `[{'lead': 'Megatron', 'pos': '11, 1', 'goal': '12, 3', 'path': 3, 'stuck': 1, 'since': 550, 'nxt': 'Smokescreen', 'done': 47}, {'lead': 'Megatron', 'pos': '10, 1', 'goal': '12, 3', 'path': 4, 'stuck': 51, 'since': 321, 'nxt': 'Smokescreen', 'done': 47}, {'lead': 'Smokescreen', 'pos': '12, 1', 'goal': '12, 3', 'path': 2, 'stuck': 0, 'since': 821, 'nxt': 'Ironhide', 'done': 47}]`

### `SYN_19347` — `sticky_plateau_early`

- done=21/100 rem=79 sim=50990 wall=500.01s
- sticky=6 force_rot=9 swap=0 exhaust=3 livelock_ai=316
- dense: `[greed_coop] livelock_mode=full unlock_gated=0 dense_maze=1 pack=157 near_pad_deg2=99 n=9`
- ON `{'stall': 14, 'watchdog': 6}` OFF `{'mid-pack-escalate': 23, 'progress': 1}`
- done_hist: `[6, 7, 9, 16, 17, 21]`
- plateau_tail: `[{'t': 26800, 'pack': 157, 'hits': 4, 'sticky': 1, 'up': 0, 'done': 16}, {'t': 32500, 'pack': 157, 'hits': 5, 'sticky': 1, 'up': 0, 'done': 21}, {'t': 38250, 'pack': 157, 'hits': 6, 'sticky': 1, 'up': 2, 'done': 21}, {'t': 46450, 'pack': 157, 'hits': 7, 'sticky': 1, 'up': 3, 'done': 21}]`
- lead_geom: `[{'lead': 'Smokescreen', 'pos': '15, 1', 'goal': '12, 3', 'path': 5, 'stuck': 1, 'since': 50, 'nxt': 'None', 'done': 21}, {'lead': 'Smokescreen', 'pos': '15, 1', 'goal': '12, 3', 'path': 5, 'stuck': 5, 'since': 550, 'nxt': 'None', 'done': 21}, {'lead': 'Smokescreen', 'pos': '15, 1', 'goal': '12, 3', 'path': 5, 'stuck': 4, 'since': 350, 'nxt': 'None', 'done': 21}]`

## 2. Cross-cutting diagnosis

1. **Sticky now fires** (P0 ok) but progress still stairs: small Δdone then long same-done plateau.
2. **Ban-drain rotate fires** but often without path breakthrough — rotate changes lead identity,
   corridor geometry (rim→interior pad) stays jammed; `swap-retreat` rare on early maps.
3. **Upgrade counter climbs** while done flat → longer ban (5000) → even less serial time.
4. After done crosses ~40, early sticky band (`done<40`) drops out; corridor band needs
   `12<rem≤30` which these maps have not reached → sticky falls back to 0 and fuse-only thrash.
5. Lead often on **bottom rim** (`y=1`) with short/medium path to pad; `nxt` peer or None;
   station no-step makes throat narrower than pre-repair maps.

## 3. Next fixes (still gated `is_synth∧dense`; do not loosen LTH/unlock/endgame hold)

### Q0 — Mid sticky continuum (close done∈[40,70] hole)

```text
is_synth ∧ dense ∧ hits≥2 ∧ pack≥130 ∧ 40≤done<75 ∧ rem>25
→ sticky=1, ban=2000..3000
```
Prevents sticky vanishing right when early maps start creeping past 40.

### Q1 — Sticky-ineffective: hard path[:5] multi-evac + peer freeze

Gate: `sticky_done==done ∧ up≥1 ∧ since_ban_or_serial≥400`
- Evacuate **all** AGVs on lead column ±1 and path[:5] to home
- Freeze non-lead carriers (`force_stay` 80 ticks) so lead alone advances
- Cap once per sticky epoch

### Q2 — Lower swap-retreat threshold on early/mid sticky

Gate: `sticky_epoch ∧ path0 blocked ≥80` (was 200) ∧ `swap_n<4`
- Prefer home-step; if blocked, lateral off-corridor then home
- Allow during ban-drain (not only serial_mode) by setting escape_goal

### Q3 — Ban length decay on upgrade (anti-starvation)

Today up↑ → ban=5000 forever. Change:
`ban = max(1200, 2500 - 400*up)` while `done` unchanged,
so later cycles spend more time in serial instead of drain.

### Q4 — Rim-spawn lead deprioritize

When choosing serial lead under sticky: prefer carriers with
`manh(pad)≤6` and not on y∈{1,20} if alternatives exist
(16491/19347 lead stuck on bottom rim).

### Q5 — Regression

`16491, 18812, 19347, 12955, 19790, 16620, 19951, 14228` + hunt stop@10

## 4. Do not touch

- Station-center traversal
- Endgame hold / LTH Manh·ban / unlock_gated entry thresholds
- Wall/sim lengthening as primary fix
