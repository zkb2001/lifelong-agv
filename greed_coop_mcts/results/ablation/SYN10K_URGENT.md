# SYN 10k Urgent SLA Re-run

- ckpt: `D:\compitition\MioVerse\final_version\greed_coop_mcts\checkpoints\facn_k_v1_2.pt`
- SLA: deadline=release_t(0)+remaining_time; timeout if finish>deadline or unfinished

| regime | maps | full100 | VALID | avg sim | avg wall | urgent | timeout_rate | avg overtime |
|--------|------|---------|-------|---------|----------|--------|--------------|--------------|
| easy | 3333 | 3333/3333 | 3333/3333 | 822.6 | 15.14 | 39996 | 0.018652 | 158.658 |
| mid | 3334 | 3334/3334 | 3334/3334 | 1688.1 | 14.74 | 40008 | 0.064462 | 61.072 |
| hard | 3333 | 3310/3333 | 3333/3333 | 2905.4 | 25.66 | 39996 | 0.194519 | 147.296 |
| ALL | 10000 | 9977/10000 | 10000/10000 | 1802.8 | 18.5 | 120000 | 0.092542 | 128.035 |
