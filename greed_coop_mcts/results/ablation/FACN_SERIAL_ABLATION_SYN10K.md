# FACN-K / Serial Recovery Ablation

Same-machine leave-one-out via downgrade switches. `avg_sim_full` / `avg_wall_full` over full100∧VALID only.

| variant | suite | regime | maps | full100 | VALID | avg done | avg sim (full) | avg wall (full) |
|---------|-------|--------|------|---------|-------|----------|----------------|-----------------|
| full | syn10k | easy | 3333 | 3333/3333 | 3333/3333 | 100.0 | 847.5 | 11.0 |
| full | syn10k | medium | 3334 | 3333/3334 | 3334/3334 | 100.0 | 1700.2 | 8.8 |
| full | syn10k | hard | 3333 | 3323/3333 | 3332/3333 | 99.9 | 3049.3 | 14.8 |
| full | syn10k | ALL | 10000 | 9989/10000 | 9999/10000 | 100.0 | 1864.5 | 11.5 |
| no_facn | syn10k | easy | 3333 | 3333/3333 | 3333/3333 | 100.0 | 1053.0 | 8.7 |
| no_facn | syn10k | medium | 3334 | 3333/3334 | 3334/3334 | 100.0 | 1700.2 | 8.5 |
| no_facn | syn10k | hard | 3333 | 3322/3333 | 3332/3333 | 99.9 | 3041.6 | 14.4 |
| no_facn | syn10k | ALL | 10000 | 9988/10000 | 9999/10000 | 100.0 | 1930.4 | 10.5 |
