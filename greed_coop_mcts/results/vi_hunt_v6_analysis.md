# VI Hunt v6 — Deep Analysis

## 0. Run setup

- Gates: deep-mid sticky `rem>20 ∧ pack≥165 ∧ hits≥3 ∧ n_same≥2` + late-mid `12<rem≤20 ∧ pack≥160 ∧ hits≥2`
- Online validate (`GREED_SKIP_TRAJ=1` + `_audit_tick`); wall=240s / sim=80k
- Hunt: `vi_hunt_stop10_v6` stop@10 → **full 10k**, only **4 VI** (quota not hit)

## 1. Headline

| metric | v5g | v6 |
|---|---|---|
| finished | ~9996 | **10001** |
| OK | ~9992 | **9997** |
| VALID_INCOMPLETE | 4 | **4** |
| INVALID | 0 (after online/seal) | **0** |

v5g VI `{16620,19951,19790,10760}` → v6 drops **10760**, picks up **11605**; **19439/15543** stay OK.

Smoke priority: `15543/10760/19439=100`; `16620=61`; `19951=77`; `19790=76` (all validate_ok).

## 2. VI taxonomy (diag `vi_diag_v6.json`)

### A. `SYN_16620` — mid_plateau_sticky_late @61

- pack=168 dense, rem=39, fuse×4, **sticky fires once at t=23450**
- Plateau: hits 1@13800 → 2@18650 → **3@23450 sticky=1** — wall already spent
- rotate=0; OFF mid-pack-escalate×14 / progress×1
- **Root:** hits≥3 for deep-mid is ~5k ticks too slow under 240s wall

### B. `SYN_19951` / `SYN_19790` — pack-gap wall-race (mid_plateau_no_sticky)

| id | done | pack | fuse | sticky | rotate | note |
|---|---|---|---|---|---|---|
| 19951 | 83 (hunt 75) | **155** | 2 | 0 | 17 | pack&lt;160/165; hits reset as done creeps 71→75 |
| 19790 | 76 | **152** | 3 | 0 | 22 | hits=2@done70 but pack&lt;160; never sticky |

- Both wall@240 with rem 17–24; v5g diag sometimes reached 100 under similar wall → **race**, not structural zero-progress
- Sticky bands miss the **pack∈[150,165)** dense corridor that still thrash-escalates

### C. `SYN_11605` — early_stall @23

- pack=**114** (&lt;140 → **no mid-pack fuse at all**), n=16, near_pad_deg2=80
- fuse_n=0, on/off mid tags empty, **rotate_n=155**, since_unload **&gt;70k**
- serial-dbg: lead on far rim `(9,20)`→pad `(9,17)`, nxt=Megatron; tube-squat `who=['Megatron']` for tens of k ticks
- **Root:** early rim/throat hostage outside mid-pack fuse gate; serial lead rotate churn without progress unlock

## 3. What v6 already proved

- Late-mid sticky still cures **19439**; deep-mid sticky **does fire** on 16620 but too late
- Online audit + arena seal: **0 INVALID** across 10k
- Mid-pack thrash reduced on guards; residual VI are **timing / pack-floor / early-pack-blind**

## 4. 改进意见（门控：`is_synth ∧ dense/serial`；不动 endgame hold / LTH Manh / ban / SH unlock_gated；不以 wall/sim 当 fix）

### P0 — deep-mid sticky 提前一档（主打 16620）

```
rem > 20 ∧ pack ≥ 165 ∧ hits ≥ 2 ∧ n_same ≥ 2  → sticky ban/cool=5000
```

- 现状 hits≥3 → sticky@23450；改 ≥2 → 预期 sticky@18650（多 ~5k tick 清廊）
- 风险：15543-class rem≈50 — 仍用 `rem>20` 但 **保留 pack≥165 ∧ n_same≥2**；若仍担心，可收窄 `rem≥35`（16620 rem=39 命中，15543@50 也命中——需 smoke 15543）
- 更稳折中：`hits≥2 ∧ rem≥35 ∧ pack≥165`（只打深高原）

### P1 — pack 走廊 sticky（主打 19951/19790）

```
12 < rem ≤ 30 ∧ pack ≥ 150 ∧ hits ≥ 2 ∧ n_same ≥ 2  → sticky (ban 4000)
```

- 覆盖 pack 152–155；与 late-mid(≥160) 衔接
- 门控 rem≤30 避开早期大 rem 误 sticky；15543 rem≈50 不进
- 备选：fuse 时若 pack∈[150,165) 且同 done hits≥2，允许 sticky 即使 n_same&lt;2（仅 evacuate+ban）——更激进，需单独 ablation

### P2 — early low-pack serial hostage（主打 11605）

```
is_synth ∧ dense ∧ done < 40 ∧ pack ∈ [100,140)
  ∧ serial ∧ since_unload ≥ 3000 ∧ lead on far-rim / tube-squat
  → 强制 mid-pack-style evacuate + ban(2000) + lead rotate lockout
```

- 不抬高全局 pack fuse 阈值（避免易图误伤）
- 关键：`since_unload` 超阈且 `tube-squat mid-hold` 连续 ≥K → 清 Megatron 类 blocker + 禁止同 lead 立即重入
- kill-switch：`GREED_EARLY_RIM_HOSTAGE=1`

### P3 — 回归护栏（每次改完必跑）

`16620, 19951, 19790, 11605, 19439, 15543, 10760, 10096` + hunt stop@10

## 5. 建议实施序

1. **P0**（deep-mid hits≥2 或 rem≥35∧hits≥2）→ 单测 16620 + 回归 15543/19439  
2. **P1** pack≥150 走廊 → 单测 19951/19790  
3. **P2** early rim hostage → 单测 11605  
4. 再跑 hunt stop@10 / 全库

## 6. 不要动

- endgame hold / LTH Manh / serial ban 语义 / SH `unlock_gated`
- 用加长 wall/sim 冒充完成
- 无门控全图 sticky（历史 15543/11605 类回归）
