# Task Assign Repair (P0 + P1)

## Changes

- **P0.1** `W_TRIP_DEST = 0` — no cross-task short-delivery ranking
- **P0.2** FIFO station candidates (first `slots` in name order); match only assigns AGVs
- **P0.3** within-batch `dest_load` bump after each pair
- **P1** fallback to classic greedy claim when `serial` / `stall≥80` / `rem≤5` / `done≥95%`

## Poison-map validation (StageNet OFF)

| id | base | ai_fix | note |
|----|------|---------|------|
| 13172 | 100 / sim 3331 | **100** / 3331 | was 93 @ wall600 |
| 17595 | 100 / 3232 | **100** / 3232 | was 81 @ wall600 |
| 16546 | 100 / 3311 | **100** / 3311 | was 98 @ simcap |
| 12246 | 100 / 21403 | **100** / 21146 | was 99 @ simcap |
| 19452 | 100 / 10979 | **100** / 10979 | was 99 @ simcap |
| 10603 | 100 / 22919 | **100** / 23101 | was 64 @ wall600 |

## Sample A/B (mid+hard 15/tier, seed=0)

| | n | avg sim | fail | ties |
|--|--|--|--|--|
| paired full100 | 30 | base=ai **2284.3** (0%) | 0/0 | **30/30** |

Repair removes the short-trip bias that caused regressions; on this sample matching≈FIFO+nearest (dest_load rarely flips picks). Poison maps that previously failed are fixed. **Decision: KEEP repair** (goal was completion safety, not +5% sim).

Artifacts: `assign_repair_ab.jsonl`, poison validation in this doc.
