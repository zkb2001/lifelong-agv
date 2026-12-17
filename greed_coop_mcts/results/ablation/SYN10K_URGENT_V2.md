# SYN 10k Urgent SLA Re-run

- ckpt: `D:\compitition\MioVerse\final_version\greed_coop_mcts\checkpoints\facn_k_v1_2.pt`
- SLA: deadline=release_t(0)+remaining_time; timeout if finish>deadline or unfinished
- note: StageNet neural downgraded; SLA assign + teacher priority_boost

| regime | maps | full100 | VALID | avg sim | avg wall | urgent | timeout_rate | avg overtime |
|--------|------|---------|-------|---------|----------|--------|--------------|--------------|
| easy | 3333 | 3333/3333 | 3333/3333 | 823.0 | 16.46 | 39996 | 0.020427 | 196.853 |
| mid | 3334 | 3334/3334 | 3334/3334 | 1687.5 | 17.87 | 40008 | 0.062138 | 63.418 |
| hard | 3333 | 3309/3333 | 3333/3333 | 2894.4 | 27.32 | 39996 | 0.192969 | 130.84 |
| ALL | 10000 | 9976/10000 | 10000/10000 | 1799.0 | 20.53 | 120000 | 0.091842 | 120.525 |
