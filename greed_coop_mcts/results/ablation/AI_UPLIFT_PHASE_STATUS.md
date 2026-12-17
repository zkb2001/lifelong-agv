# AI uplift plan status (timeout / sim)

## Done

| Phase | Item | Status |
|-------|------|--------|
| 0 | Freeze assign-RL (`GREED_ASSIGN_RL` default off; loop needs `--force-deprecated`) | Done |
| 1 | D-TP scoring + DAD defer + steal/priority aligned to cong+SLA | Done |
| 1 | hard5 / hard120 A/B vs `syn10k_urgent.jsonl` | Done |
| 2 | FACN urgent FT → `facn_k_v1_3.pt` (distill from v1.2) | Done |
| 2 | Offline ranking residual → `assign_rank_v1.pt` (clip + blend≥1) | Done |
| 3 | PACE-lite externality → `pace_ext_v1.pt` | Done |

## Env knobs

- `GREED_DTP_ALPHA` (default 0.4)
- `GREED_DAD=0/1` (default on)
- `GREED_ASSIGN_RANK=1` + `GREED_ASSIGN_RANK_CKPT` (auto if ckpt exists)
- `GREED_PACE=1` + `GREED_PACE_CKPT` / `GREED_PACE_LAMBDA`
- `GREED_FACN_CKPT` → prefer `facn_k_v1_3.pt`

## A/B (vs syn10k_urgent baseline)

### hard5 (`phase1_rules_v3`)

- timeout mean: **0.200** vs old **0.167** (n=5; 19431 alone drives the gap)
- full100: **1.0**, avg_sim_full ≈ 2823

### hard120 (`phase1_rules`, FACN v1.2, no rank/pace)

- timeout mean: **0.610** vs old **0.649** → **~6.0% relative drop**
- full100: **0.975**
- avg_sim_full: **4384** vs old **4522** (sim improved)

### hard120 (`stack_v1` = D-TP/DAD + FACN v1.3 + rank + PACE)

- timeout mean: **0.612** vs old **0.649** → **~5.7% relative drop**
- full100: **0.950** (slightly below phase1-only)
- avg_sim_full: **4156** vs old ~4368 (best sim so far)

**Verdict:** Phase1 rules give the timeout win; FACN-FT + PACE mainly press sim.
PACE stays **opt-in** (`GREED_PACE=1`) because full100 dipped on hard120.
Default runtime: D-TP/DAD on, FACN prefers `v1_3`, rank auto if ckpt present, PACE off.
Target ≥15–20% timeout drop not yet met on hard120 — further gains need tighter SLA curricula / more preference data, not free assign-RL.

## Bench

```bash
python -m greed_coop_mcts.results._bench_phase1_ab --set hard120 --workers 6 \
  --ckpt greed_coop_mcts/checkpoints/facn_k_v1_3.pt \
  --rank-ckpt greed_coop_mcts/checkpoints/assign_rank_v1.pt \
  --pace --pace-ckpt greed_coop_mcts/checkpoints/pace_ext_v1.pt \
  --tag stack_v1
```
