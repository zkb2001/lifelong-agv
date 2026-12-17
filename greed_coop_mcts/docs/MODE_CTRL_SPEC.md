# ModeNet Control Stack (dual −10 / −20) — ACTIVE

**Tree:** `final_version_ai` only. Rule / `remaining_time` / RRSC / VALID frozen.

## Why this path

| Closed | Why |
|---|---|
| A+B assign RL (`AB_CTRL_SPEC`) | BC still to_rel **−121%**; PPO worse |
| NPA / K-winner distill | Lex greedy blocks K→1 transfer |
| Net-primary assign | Holdout regression |

**Keep** FleetAssign **structural lex** + freeze `fleet_assign_v3_best_dual.pt`.  
**Learn** episode-level **regime** (steal / MO / FACN / serial aggressiveness) via ModeNet —  
amortizes the K-search win at the *control plane*, not the pair scorer.

## Control

| Piece | Role |
|---|---|
| FleetAssign lex | Pair assign (frozen ckpt) |
| PureCtrl SerialNet | Soft serial gate (existing) |
| **ModeNet** | Pick discrete regime from map/static feats at episode start |

## Regimes (v1)

| id | name | env |
|---|---|---|
| 0 | base | PureCtrl + MO×1 + mild steal |
| 1 | steal_hard | `GREED_PURE_HARD_STEAL=1` |
| 2 | mo15 | `GREED_PURE_MO_AMP=1.5` |
| 3 | facn_dual | prefer `facn_k_dual_v1.pt` |
| 4 | steal+mo15 | hard steal + MO×1.5 |

## Flags

| Env / CLI | Role |
|---|---|
| `GREED_MODE_CTRL=1` | Enable ModeNet before solve |
| `GREED_MODE_CKPT` | Override `checkpoints/mode_ctrl_v1.pt` |
| `GREED_MODE_ID` | Force regime id (sweep / debug) |
| Bench `--mode mode_ctrl` | PureCtrl + ModeNet, K=1 |

## Train

```text
python -m greed_coop_mcts.dump_mode_teacher --n-maps 40 --workers 4 --set hard
python -m greed_coop_mcts.train_mode_bc --epochs 12
python greed_coop_mcts/results/_bench_ai_vs_baseline.py --mode mode_ctrl --set hard_holdout --workers 4 --wall 180 --tag mode_v1
```

## Gates (holdout K=1)

Same dual−10 / dual−20 as PureCtrl. Must beat freeze PureCtrl K1 (~to_rel +0.9%).

## Abandoned

- `GREED_ASSIGN_AB` / `ab_ctrl_*` — do not revive as dual path
