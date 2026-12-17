# Task Assign SYN 10k

AI assign ON, StageNet OFF (production defaults).

| variant | regime | maps | full100 | VALID | avg done | avg sim (full) | avg wall (full) |
|---------|--------|------|---------|-------|----------|----------------|-----------------|
| ai_assign | ALL | 10000 | 9986/10000 | 10000/10000 | 99.98 | 1728.5 | 13.15 |
| ai_assign | easy | 3333 | 3333/3333 | 3333/3333 | 100.0 | 790.2 | 11.02 |
| ai_assign | mid | 3334 | 3334/3334 | 3334/3334 | 100.0 | 1597.0 | 9.72 |
| ai_assign | hard | 3333 | 3319/3333 | 3333/3333 | 99.939 | 2802.9 | 18.75 |

## vs prior syn10k full (reference; StageNet ON)

- paired full100: 9980
- avg sim old→ai: 1846.4 → 1727.0 (6.47%)
- ai_wins/old_wins: 7134/2823
- note: old=facn_serial full (StageNet ON); ai=production (StageNet OFF+assign)
