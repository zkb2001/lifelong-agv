# Hard-Curriculum Midgame AI v4 — StageHorizon (ACTIVE)

**Tree:** `final_version_ai` only. Meeting shell / RRSC / VALID / assign lex frozen.  
**No runtime hard-gate.** Hard maps = train filter only.

> Supersedes mid_v1/v2 per-tick 5-way and mid_v3 GRU×H action heads.

## Why redesign (again)

| Prior | Problem |
|---|---|
| mid_v1/v2 `N/S/E/W/Wait` | Per-tick myopic; fights commit follow |
| mid_v3 H=12 action sequence | NN-unfriendly; misses pickup/unload **stage** semantics |
| StageNet alone | Endpoint kinds exist, but no midgame WAIT / horizon yield |

**v4:** one network = StageNet-style **candidate endpoint** + **wait_k**, decoded by Meeting `plan_committed` (+ wait prefix).

---

## I/O (v4 StageHorizon)

### When

**Only inside `run_meeting`** (meeting ticks). Between meetings: follow commits.

### Candidates (K=5)

| id | kind | cell |
|---:|---|---|
| 0 | WAIT | stay at cur |
| 1 | FINAL | task goal |
| 2 | APP_A | mid-path |
| 3 | APP_B | mid-path |
| 4 | CLEAR | local yield pocket |

`wait_k ∈ {0,1,2,4}` — prefix that many stays onto the PathCommit after prioritized planning.

### Input (per agent)

1. Map `(6,20,20)` — obstacle / agents / unload / pickup / ego / goal  
2. Agent vec (12-d) — StageNet agent feat + done_frac / remaining / stall / urgent  
3. Cand feats `(5,10)` + mask  

### Output

- Endpoint logits over K candidates  
- wait_k logits (4-way)  
- Priority scalar (feeds Meeting serialization)

Decode: `stage_goals ← chosen cells` → `plan_committed` → `apply_wait_prefixes` → `window_repair`.

### Process supervision (required)

```text
stage_ref = StageNet.choose_batch          # frozen Meeting head
stage_exec = StageHorizon.choose_stages    # explore / deploy

# Shadow (deepcopy progress; no stats): StageNet-only Meeting
sg_ref, pri_ref = resolve_stage_goals(stage_ref)
commits_ref = plan_committed(sg_ref)
annotate: meet_endpoint / meet_wait_k ← stage_goal + commit wait prefix

# Exec: joint or StageNet
sg, pri = resolve_stage_goals(stage_exec)
commits = plan_committed(sg) + wait prefixes
```

This captures CLEAR demotions, contested WAIT, pad-egress — not teacher FINAL collapse.

---

## Architecture

```text
CNN(map 6×20×20) → map_h
MLP([agent, map_h]) → h
score_k = MLP([cand_k, h])     # masked
wait_k  = MLP(h)               # 4 classes
priority = MLP(h)
```

Checkpoint: `checkpoints/midgame_v4_stage.pt`

---

## Hook

```text
run_meeting(..., joint_policy=midgame_pol):
  stage_ref = stage_sel.choose_batch(...)
  stage_choices = joint.choose_stages(...) if joint else stage_ref
  if joint.record: shadow StageNet Meeting → annotate_process_supervision
  resolve_stage_goals(stage_choices) → plan_committed → wait prefixes → repair
```

`GREED_MIDGAME=1` loads StageHorizon into `solve` as `joint_policy`.

---

## Teacher / train

1. Hard filter offline (to≥15% / high sim / pack); exclude holdout  
2. trial0 = Meeting+StageNet only; trial>0 = StageHorizon explore+record  
3. Keep explore that beats trial0 timeout (and dual vs rule)  
4. Labels = winning `endpoint_id` + `wait_k_id` (`done_frac < 0.7`)  
5. AWAC on explore endpoint+wait + soft KL to **Meeting process labels**:
   shadow StageNet path → `resolve_stage_goals` + `plan_committed` → map
   `stage_goal`/commit wait prefix → `(meet_endpoint_id, meet_wait_k_id)`
   (not raw teacher FINAL argmax)  



```bash
python -m greed_coop_mcts.dump_midgame_offline --set hard5 --trials 8
python -m greed_coop_mcts.train_midgame_awac --epochs 40
```

---

## Deploy flags

| Env | Role |
|---|---|
| `GREED_MIDGAME=1` | Enable joint StageHorizon in meetings |
| `GREED_MIDGAME_CKPT` | `checkpoints/midgame_v4_stage.pt` |
| `GREED_MIDGAME_H` | Horizon / wait clip (default 12) |
| `GREED_MIDGAME_EXPLORE=1` | Dump-time sampling |
| `GREED_MIDGAME_RECORD=1` | Record labels |

Bench: `--mode midgame` → PureCtrl + v4 StageHorizon.

---

## Gates

| Gate | Standard |
|---|---|
| G0 | hard5 full100; midgame only on meet ticks |
| G1 | hard5 to_rel ≥ PureCtrl K1 (~0); sim_rel ≥ −5% |
| G2 | holdout beat PureCtrl K1; chase dual−10 |

---

## Results log

| Run | to_rel | sim_rel | notes |
|---|---:|---:|---|
| mid_v3 hard5 | **−10%** | **−1.3%** | GRU×12 closed as primary |
| dump v4 hard5 | — | — | kept **2/3**; process labels WAIT 42% / FINAL 57% |
| AWAC 40ep | awac≈2.41 | kl 2.29→1.71 | process KL; `midgame_v4_stage.pt` |
| mid_v4 hard5 (old) | **−30%** | **−13%** | pre-process-sup; FINAL collapse |
| mid_v4 process KL | **−10%** | **−3.6%** | WAIT/FINAL process labels |
| mid PPO→AWAC hard5 | **−30%** | **−0.6%** | 1 win only; PPO ep2+ all skip — regress vs process KL |

## Closed

- mid_v1/v2 per-tick 5-way residual  
- mid_v3 free H-step action heads as primary  
- Runtime hard/easy gate  
- AB / ModeNet / nolex assign as primary  
