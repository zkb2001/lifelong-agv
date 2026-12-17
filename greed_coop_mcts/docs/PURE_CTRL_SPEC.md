# Pure AI Control Stack Spec (dual −10 / −20) — SUPPORT LAYER

> **Active dual path:** [`MODE_CTRL_SPEC.md`](MODE_CTRL_SPEC.md) (`GREED_MODE_CTRL`).  
> AB assign RL abandoned. This stack (FleetAssign lex + Serial/FACN) is the freeze base.

**Tree:** `final_version_ai` only. Rule baseline in `final_version` is frozen  
(remaining_time / RRSC / VALID unchanged).

**Primary KPI (plan freeze):** paired full100 vs rule on `hard_holdout100`  
(and ladder sets). Wall-truncated wins do **not** count.

| Gate | Pass when (full100-paired) |
|---|---|
| dual−10 | `timeout_rel ≥ 0.10` **and** `sim_rel ≥ 0` |
| dual−20 | `timeout_rel ≥ 0.20` **and** `sim_rel ≥ 0` |

Also report per-map `dual10_map_frac` / `dual20_map_frac`. Assign-only ceiling  
(~to −5–10%, dual20 map ~10–19%) is **insufficient** → replace larger control  
handles with AI (Serial / FACN / Stage), then joint teacher.

---

## Env / flags

| Flag | Role |
|---|---|
| `GREED_MODE_CTRL=1` | **Active:** ModeNet regime on top of PureCtrl |
| `GREED_ASSIGN_AB=1` | Abandoned assign RL (`AB_CTRL_SPEC.md`) |
| `GREED_ASSIGN_PURE=1` | FleetAssign pure surface (freeze base) |
| `GREED_PURE_CTRL=1` | Enable PureCtrlBundle (SerialNet gate + optional dual FACN slot) |
| `GREED_SERIAL_CKPT` | Override SerialNet weights (default `checkpoints/serial_net_v1.pt`) |
| `GREED_SERIAL_RECORD=1` | Dump heuristic serial ON/OFF obs → `results/serial_teacher/` |
| `GREED_PURE_FORCE_STAGE=1` | Force StageNet neural ON (Phase 3) |
| `GREED_FACN_DUAL=1` / auto under PURE_CTRL | Prefer `facn_k_dual_v1.pt` if no `GREED_FACN_CKPT` |
| Bench `--mode ab_ctrl` | A+B single-trial eval |
| Bench `--mode pure_ctrl` | Legacy FleetAssign + PURE_CTRL |

Hard endgame hold (`_endgame_hold`) **always** forces serial ON (safety floor).  
Soft endgame / watchdog / stall-recover are **gated** by SerialNet  
(`heuristic_fire=True`, lower allow thresh).

---

## Phase ladder

### Phase 0 — Shared obs + bundle (DONE)

| Item | Path |
|---|---|
| Ctrl obs 16-d | `fleet_ctrl_obs.py` |
| Bundle + env | `pure_ctrl_bundle.py` |
| Hook | `solve.py` loads bundle when `GREED_PURE_CTRL` |

**Gate 0:** import + solve smoke with PURE_CTRL loads without error.

### Phase 1 — SerialNet (DONE wiring; iterate BC)

| Item | Path |
|---|---|
| Net + sticky controller | `serial_net.py` → `serial_net_v1.pt` |
| BC train | `train_serial_bc.py` (dump + synth prior) |
| Label dump | `dump_serial_teacher.py` (`GREED_SERIAL_RECORD`) |
| Solve gate | `_serial_ai_allow` on soft serial enters |

**Gate 1:** hard5 / holdout: full100 stable; pure_ctrl ≤ assign-only regression  
(no large timeout/sim blow-up). *Status:* holdout k1 ≈ assign-only gates_k1  
(to_rel ≈ +0.9%, dual10 map 2%).

### Phase 2 — FacnDual (SEED + iterate)

| Item | Path |
|---|---|
| Dual slot seed | `train_facn_dual.py` → `facn_k_dual_v1.pt` (copy of K v1_2) |
| Prefer under PURE_CTRL | `pure_ctrl_bundle.prefer_facn_dual` |

**Gate 2:** dual FACN does not hurt sim vs Phase 1; then replace seed with  
**K-sweep teacher** (oracle / filtered dual wins) + fine-tune absolute-K head.

### Phase 3 — Force StageNet (OPT-IN)

| Item | Path |
|---|---|
| `GREED_PURE_FORCE_STAGE` | `pure_ctrl_bundle.force_stage_net` → `asa_stage_net=True` |
| Bench | `--force-stage` strips `stagenet` from `GREED_DOWNGRADE` |

**Gate 3:** with force-stage, sim_rel ≥ 0 on holdout subset **or** abort force and  
sim-constrained Stage BC only.

### Phase 4 — Joint dual-filtered teacher

| Item | Path |
|---|---|
| Teacher dump | `dump_pure_ctrl_teacher.py` (keep maps with dual−10 vs rule) |
| Distill | Serial BC + FleetAssign BC on **kept** only; optional FACN K labels |

**Gate 4:** after distill, holdout **hit_dual_10pct_full** or map_d10 ≥ 0.25  
with sim_rel ≥ 0 aggregate.

### Phase 5 — dual−20 ladder

1. Episode `pure_k=4` (full wall / trial) under pure_ctrl + best ckpts.  
2. If still short: expand teacher to syn1000 / hard_dual; Facn K sweep;  
   Stage force only if sim OK.  
3. **Stop condition:** `hit_dual_20pct_full` on `hard_holdout100`  
   (`timeout_rel≥0.20` ∧ `sim_rel≥0`).

**Gate 5 = project success for this spec.**

---

## Bench commands

```text
# Phase 1 / regression
python greed_coop_mcts/results/_bench_ai_vs_baseline.py --mode pure_ctrl --set hard5 --workers 4 --wall 180 --tag ctrl_smoke

# Holdout dual ladder
python ... --mode pure_ctrl --set hard_holdout --workers 4 --wall 180 --pure-k 1 --tag ctrl_v1
python ... --mode pure_ctrl --set hard_holdout --workers 4 --wall 180 --pure-k 4 --tag ctrl_k4
python ... --mode pure_ctrl --set hard_holdout --workers 4 --wall 180 --pure-k 4 --force-stage --tag ctrl_k4_stage

# Labels / distill
python -m greed_coop_mcts.dump_serial_teacher --set holdout20 --workers 4
python -m greed_coop_mcts.train_serial_bc --epochs 12
python -m greed_coop_mcts.dump_pure_ctrl_teacher --limit 100 --dual-min 0.10
```

Baseline JSONL: sibling `final_version/.../syn10k_urgent.jsonl` (rule freeze).

---

## Module map

```text
fleet_ctrl_obs.py       shared 16-d obs
serial_net.py           SerialNet + SerialController
pure_ctrl_bundle.py     GREED_PURE_CTRL orchestration
train_serial_bc.py      BC (+ synth prior)
dump_serial_teacher.py  heuristic serial labels
train_facn_dual.py      dual FACN slot
dump_pure_ctrl_teacher.py  dual-filtered joint keep list
solve.py                _serial_ai_allow + report fields
results/_bench_ai_vs_baseline.py  pure_ctrl / dual metrics
```

## Freeze / non-goals

- Do **not** edit `final_version` rule solvers for KPI.  
- Do **not** count wall-timeout wins as dual success.  
- Do **not** rename PureAssign into classical claim matching.  
- VALID / RRSC geometry invariants remain (`SYSTEM_SPEC.md`, `SOLVE_RECOVERY_SPEC.md`).

## Progress log

| Date | Milestone | Holdout note |
|---|---|---|
| 2026-12-12 | Ph0–1 wired; serial BC; Ph2 seed; Ph3 flag | ctrl_v1 k1: to_rel +0.9%, sim_rel −2%, dual10 map 2% |
| 2026-12-12 | Spec filed; SerialNet propose; fleet dual20 FT; ensemble K | k4 / ensemble / force-stage ladder in flight |
| 2026-12-12 | ctrl_mo15_k1 (MO×1.5 + hard steal+) | to_rel +0.9%, sim≈0, dual10 map 2% — no lift vs k1 |
| 2026-12-12 | ctrl_best_k4 (best_dual + PureCtrl + MO×1.5) | to_rel **+4.2%**, sim_rel −0.6%, dual10 map 10% |
| 2026-12-12 | ctrl_k4_mo1 (best_dual + PureCtrl + MO×1) | to_rel **+4.7%**, sim_rel **+2.3%**, dual10 map 10% |
| 2026-12-12 | ctrl_k4_stage (K4 + force StageNet) | to_rel +4.2%, sim_rel **−0.5%**, dual10 map 12% — Stage 暂不强制 |
| 2026-12-12 | teacher dual≥10% / ≥5% (k1) | kept **2/100** only; k4_mo1 has 10 map dual−10 seeds |
| 2026-12-12 | ctrl_k4_serial2 (retrained SerialNet) | to_rel +4.7%, sim_rel **−1.1%** / rebench +1.0%, map_d10 ~10% — 不及 mo1 |
| 2026-12-13 | ctrl_k8_mo1 (PureCtrl K=8 ceiling) | to_rel **+5.2%**, sim_rel **+2.7%**, map_d10 **13%**, map_d20 12%; wall_hits=9 — **K 饱和** |
| 2026-12-13 | ctrl_ens_k4 (fleet-ensemble K=4) | to_rel **+1.0%**, sim_rel **−0.9%**, map_d10 **2%** — **ensemble 弃用**，锁 best_dual |
| 2026-12-13 | fleet PPO Ph5 (hard×8ep from freeze best_dual) | train dual~0.19 @ep8 |
| 2026-12-13 | ctrl_k4_ppo5 (new best_dual) | to_rel **+4.2%**, sim_rel **+1.0%**, map_d10 **8%** — **不及 freeze**；已恢复 `*_freeze_k4mo1`→best_dual |
| 2026-12-13 | sla_oracle_ceil (hand SLAOracle) | to_rel **+2.3%**, sim_rel **−5.3%**, map_d10 4% — **oracle ≪ PureCtrl dual**；20% 不在 oracle 面 |
| 2026-12-13 | FacnDual wiring | bench 曾钉死 v1_2；改为 pure_ctrl 默认 dual slot + `--facn-ckpt` |
| 2026-12-13 | ctrl_k4_facndual (urgent-ft FACN) | to_rel **+4.7%**, sim_rel **+1.0%**, map_d10 10% — **≈ mo1 超时、sim 略差**；FacnDual 暂非主杠杆 |
| 2026-12-13 | ctrl_k4_step4 (step-k=4) | to_rel **+1.4%**, sim_rel **+1.9%**, map_d10 12% — **step-k 弃用** |
| 2026-12-13 | PureCtrl mild hard-steal default | hard ticks: +steal_max/+defer；修 cap=3→4 |
| 2026-12-13 | ctrl_k4_steal (mild steal + freeze fleet) | to_rel **+4.7%**, sim_rel **+3.5%**, map_d10 10% — **新冻结**（超时同 mo1、sim 更好） |
| 2026-12-13 | ctrl_k4_bcdual (hard_dual BC fleet) | to_rel **+4.2%**, sim_rel **+0.2%**, map_d10 7% — **不及 steal 冻结** |
| 2026-12-13 | **BUG** `_trial_key` `x or 1.0` | timeout=0 被当成 1.0 → K-select 偏好坏 explore（16272: greedy0 → 选0.75） |
| 2026-12-13 | ctrl_k4_keyfix | to_rel **+11.3%**, sim_rel **−0.7%**, map_d10/20 **12%**; 16272→0 |
| 2026-12-13 | ctrl_k8_keyfix | to_rel **+12.7%**, sim_rel **+5.7%**, map_d10 **18%**, map_d20 **16%** — **hit_dual_10pct_full**；wall_hits=14 |
| 2026-12-13 | ctrl_k12_mild (temp≤1.15) | to_rel **+10.8%**, sim_rel **+2.7%**, wall_hits=35 — **不及 k8**；mild explore 弃用 |
| 2026-12-13 | ctrl_k8_mo125 (MO×1.25) | to_rel **+11.3%**, sim_rel **+5.3%** — **不及 keyfix**；MO 锁 1.0 |
| 2026-12-13 | ctrl_k8_w240_hs (wall240+HARD_STEAL) | to_rel **+11.3%**, sim_rel **+5.4%** — **不及 keyfix**；强 steal 弃用 |
| 2026-12-13 | ctrl_k8_adaptmo (hard MO1.35) | to_rel **+11.3%** — **不及 keyfix**；撤销 adaptive MO；恢复 uncapped explore |
| 2026-12-13 | ctrl_k16_keyfix | to_rel **+16.9%**, sim_rel **+7.9%**, map_d10 **26%**, map_d20 **23%**; wall_hits=53 — **距 dual−20 ~3pp** |
| 2026-12-13 | ctrl_k16_w240 | to_rel **+16.9%**, sim_rel **+8.1%** — 超时持平；wall 加长无增益 |
| 2026-12-13 | ctrl_k32_es (K32+early-stop) | to_rel **+17.4%**, sim_rel **+7.9%**, map_d20 23%; remain 176 — **K 接近饱和**（相对 K16 仅 +0.5pp） |
| (freeze best / search ceil) | **ctrl_k32_es** | dual−10 ✅；dual−20 差 ~2.6pp；下一步应蒸馏→K=1 |
| (keep) | 大结果冻结：`results/ablation/key_ladder_keep/` | k4_steal / k8_keyfix / k16_keyfix / k16_w240 / k32_es |
| (gen) | syn10k `freeze_k1` | n=10000 full100 **99.75%**(rule 99.77%)；to_rel **+0.1%**, sim_rel **−0.2%**；map_d10 **4.7%** — **全量几乎平局** |
| 2026-12-13 | K-winner distill start | `dump_k_winner_teacher` from k32；PureCtrl miss/slack 微加码；→BC→K=1 |
| 2026-12-13 | ctrl_k1_kdistill (all winners BC) | to_rel **+0.9%**, sim_rel **−1.0%** — **未蒸进 K=1** |
| 2026-12-13 | ctrl_k1_sla_only (freeze+miss extra) | to_rel **+0.9%**, sim_rel **−1.4%** — miss 加码无益，已撤回 |
| 2026-12-13 | greedy-only BC (19 maps / 8.6k steps) | `kdistill_g` K1 仍 +0.9% — BC 无效 |
| 2026-12-13 | **root cause** | greedy 为结构 lex，net 只打平手 → 蒸馏传不进 K=1 |
| 2026-12-13 | PureCtrl net-greedy | kdistill **−1.4%** to / freeze **−2.3%** to — **全量 argmax 有害** |
| 2026-12-13 | miss-first + net-in-tie | to_rel **+1.9%**, sim_rel **−2.9%**, full100 **0.99** — 仍差；**已恢复 lex greedy** |
| (K=1 status) | lex + best_dual / BC | ~**+0.9%** to — 与 K32 搜索天花板 **+17.4%** 缺口大；BC 难蒸因 lex 主导 |
| 2026-12-13 | PPO dual FT (hard×10) | train dual~0.23@ep8；K1 `ctrl_k1_ppo` 仍 **+0.9%** — lex 下 PPO 也不传 |
| 2026-12-13 | low-temp explore deploy | K1/K4 temp0.5：**to −0.5%**, sim 更差 — 弃用；单次采样≠K-select |
| (deploy reality) | K=1 ~+0.9%；K8 search +12.7%；K32 search +17.4% | 蒸馏/PPO/改 greedy/低T采样均未把搜索收益落到 K=1 |
| (prev dual+) | ctrl_k4_steal | to_rel +4.7%, sim_rel +3.5% |
| (freeze best) | **ctrl_k4_mo1** (K8 略优但贵 2× wall) | to_rel **+4.7%**, sim_rel **+2.3%**, map_d10 10% |
| (episode ceil) | **ctrl_k8_mo1** | to_rel **+5.2%**, sim_rel **+2.7%** — still ≪ dual−20 |
| (best known) | assign-only `ceil_k4` (no PureCtrl) | to_rel **+5.2%**, sim_rel **+2.0%**, dual10 map 10% |
| (target) | Gate 5 `hit_dual_20pct_full` | timeout_rel≥0.20 ∧ sim_rel≥0 |
| 2026-12-14 | **NPA / K-winner closed** | deleted; briefly → AB |
| 2026-12-15 | **AB abandoned** | holdout BC −121%; dual path → `MODE_CTRL_SPEC.md` |

**Gap note:** FleetAssign lex + K-search distill saturated (~K1 ±1%, search ~+17%).
Active path is **ModeNet** (episode regime over freeze PureCtrl; lex assign kept).

### Extra levers (Phase 5)

- `--fleet-ensemble` + `--pure-k 4`: rotate dual20 / best_dual / gates / v3.
- SerialNet **propose** mid-pack under urgent+wall pressure (`solve.py`).
- `run_dual20_ladder.py`: chain k1 → k4 → k4+force-stage.
- Prefer ckpt order: `v3_dual20` → `v3_best_dual` → `v3_gates` → `v3`.
