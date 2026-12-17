# A+B Control Stack — ABANDONED (2026-12-15)

> **Do not continue.** Active dual path: [`MODE_CTRL_SPEC.md`](MODE_CTRL_SPEC.md).  
> Holdout BC-only to_rel **−121%**; PPO worse. Assign-side attention RL closed.

**Tree:** `final_version_ai` only. Rule baseline / `remaining_time` / RRSC / VALID /
meeting short-window PP stay frozen.

~~Replaces closed K-winner distill + NPA preference path.~~

## Control

| Piece | Role |
|---|---|
| **A** `DeferGateNet` | Per-tick: defer Normals? + steal gain/max |
| **B** `AttentionAssignNet` | AGV×task attention scores; no lex / MO residual |

Safety: never defer when any urgent has non-positive pickup slack.

## Flags

| Env / CLI | Role |
|---|---|
| `GREED_ASSIGN_AB=1` | Enable AB policy in `solve.py` |
| `GREED_ASSIGN_CKPT` | Override `checkpoints/ab_ctrl_v1.pt` |
| Bench `--mode ab_ctrl` | Single-trial holdout / syn eval |

## Features (ab_v2)

True pairwise: `d_pick / d_trip / cong / eta / miss / steal` in `PAIR_DIM=6`.
AGV/task set encodings stay separate; scores = attention + pair bias.

## Train

```text
# 1) FleetAssign strong-traj → AB teacher dump
python -m greed_coop_mcts.dump_ab_teacher --n-maps 40 --workers 4 --set hard

# 2) BC warm-start
python -m greed_coop_mcts.train_ab_bc --epochs 8 --out greed_coop_mcts/checkpoints/ab_ctrl_v1.pt

# 3) dual PPO from BC
python -m greed_coop_mcts.train_ab_ctrl --epochs 8 --maps-per-epoch 10 --workers 4 --set hard --init greed_coop_mcts/checkpoints/ab_ctrl_v1.pt
```

Reward: `−timeout − λ·Δsim` (+ VALID/full100).

## Gates (holdout, K=1)

| Gate | Pass |
|---|---|
| G0 | smoke VALID |
| G1 | `to_rel ≥ 0.08` and `sim_rel ≥ −0.02` |
| G2 | `hit_dual_10pct_full` |
| G3 | `hit_dual_20pct_full` |
| G4 | syn10k not materially worse (after G2) |

## Deleted (do not revive)

- `dump_k_winner_teacher.py`, `dump_npa_pref.py`, `train_fleet_npa.py`
- `NPA_DUAL20_SPEC.md`, K-select dual ladders
- Episode multi-trial K-winner as dual path

## Results log (2026-12-14)

| Run | to_rel | sim_rel | notes |
|---|---:|---:|---|
| smoke SYN_13541 cold | — | — | full100 VALID |
| train hard×6ep cold PPO | train to~0.7 | — | many sim skips; dual~ negative |
| holdout cold `ab_v1` | **−309%** | **−145%** | to 71% vs rule 17.8%; G1–G3 **fail** |
| Fleet→AB teacher | — | — | hard 25/40 keep, 2556 steps |
| BC warm-start 8ep | loss 2.71→2.33 | — | `ab_ctrl_v1_bc.pt` |
| dual PPO 8ep after BC | train to 0.60–0.73 | — | skip≈all; dual~ −0.02→−0.87 |
| holdout BC+PPO last | **−212%** | **−184%** | to 55.6% vs 17.8%; dual10/20 **fail** |
| holdout BC-only | **−121%** | **−141%** | to 39.2% vs 17.8%; full100=100%; dual **fail** |

G2 not passed → syn10k G4 deferred. BC beats cold/PPO but still far from rule; AB
attention assign does not yet match FleetAssign teacher quality on holdout.
