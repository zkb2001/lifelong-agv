# StageNet Downgrade Ablation

Same-machine leave-one-out: `full` vs `no_stagenet` (`GREED_DOWNGRADE=stagenet` / `use_stage_net=False`).
`avg_sim_full` / `avg_wall_full` over full100∧VALID only.

| suite | variant | regime | maps | full100 | VALID | avg done | avg sim (full) | avg wall (full) |
|-------|---------|--------|------|---------|-------|----------|----------------|-----------------|
| syn10k | full | easy | 3333 | 3333/3333 | 3333/3333 | 100.0 | 847.5 | 11.0 |
| syn10k | full | medium | 3334 | 3333/3334 | 3334/3334 | 100.0 | 1700.2 | 8.8 |
| syn10k | full | hard | 3333 | 3323/3333 | 3332/3333 | 99.9 | 3049.3 | 14.8 |
| syn10k | full | ALL | 10000 | 9989/10000 | 9999/10000 | 100.0 | 1864.5 | 11.5 |
| syn10k | no_stagenet | easy | 3333 | 3333/3333 | 3333/3333 | 100.0 | 839.8 | 17.0 |
| syn10k | no_stagenet | medium | 3334 | 3332/3334 | 3334/3334 | 100.0 | 1700.4 | 17.0 |
| syn10k | no_stagenet | hard | 3333 | 3320/3333 | 3333/3333 | 100.0 | 3019.6 | 24.9 |
| syn10k | no_stagenet | ALL | 10000 | 9985/10000 | 10000/10000 | 100.0 | 1851.8 | 19.6 |
| sh40 | full | ALL | 40 | 40/40 | 40/40 | 100.0 | 2266.2 | 29.9 |
| sh40 | no_stagenet | ALL | 40 | 39/40 | 40/40 | 99.975 | 1598.6 | 21.8 |

## Takeaways

- **SYN 10k:** completion nearly unchanged (9989→9985). Mean sim ≈ flat; **wall +70%** without StageNet (11.5s→19.6s).
- **SH40:** full 40/40; no_stagenet **39/40** — **SH17** stalls at done 99/100 (sim hit 80000). Among 39 paired full100 maps, mean Δsim(no−full)≈+67.6.
- StageNet’s measured wins: **wall-clock** on SYN bulk, **completion** on SH17-class dense maps — not large avg-sim gains on SYN.

## Artifacts

- `stagenet_ablation_syn10k.jsonl`
- `stagenet_ablation_sh40.jsonl`
