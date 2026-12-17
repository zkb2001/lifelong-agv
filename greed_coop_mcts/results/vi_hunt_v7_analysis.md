# VI Hunt v7 — Deep Analysis

## 0. Setup / delta from v6

Applied:
- **P0** deep-mid sticky `rem>20 ∧ pack≥165 ∧ hits≥2`（原 hits≥3）
- **P1** corridor sticky `12<rem≤30 ∧ pack≥150 ∧ hits≥2 ∧ n_same≥2` ban=4000
- **P2** early-rim-hostage（11605 类）

Hunt: stop@10 → **全库 10000 unique**（断点续跑）；online validate；wall=240。

## 1. Headline

| | v6 | v7 |
|---|---|---|
| unique maps | 10001 | **10000** |
| OK | 9997 | **9995** |
| VALID_INCOMPLETE | 4 | **5** |
| INVALID | 0 | **0** |

v6→v7：`11605` **修好**；新增 `14228@99`、`15448@63`；残留 `16620/19951/19790`。

Smoke 当时：`11605/15543/10760/19439=100`；`16620=61`（sticky 已提前）；`19951/19790` 仍 VI。

## 2. VI taxonomy (`vi_diag_v7.json`)

### A. `SYN_16620` — sticky 生效但打不穿 @61

- pack=168，sticky@**18650 hits=2**（P0 成功提前；v6 要到 23450）
- 之后仍 done=61 到 wall；lead `Sunstreaker (14,1)→(12,3)`，`nxt=Ratchet`，rotate=0
- **根因：** ban+park+evacuate 不够拆远 rim 堵喉；需要 sticky 后的**强制开路**（path[0] swap / 多 blocker shove），而非再提早 hits

### B. `SYN_19790` — corridor 被 `n_same` 挡住 @72

- pack=152，hits=**2@done70**，rem=30 → **本应命中 P1**，但 `sticky=0`
- 唯一解释：fuse 时 `n_same < 2`
- **根因：** P1 门控过严

### C. `SYN_19951` — hits 被 done 微升重置 @75

- pack=155，仅 hits=1@done71；done 爬到 75 清零 hits，永远不到 2
- lead 远 rim `(5–6,20)`，rotate=13
- **根因：** 同高原「微进度」重置 fuse hits；走廊 sticky 等不到 hits=2

### D. `SYN_14228` — rem=1 LTH 空转 @99

- `last-task-fallback×8`，manh 卡在 4；lead `(10,19)` nxt=`Bluestreak`
- fallback OFF→再 ON→再 fallback，烧完 240s
- **根因：** fallback 只退 serial，未清 path 链上多 blocker；**不放宽** Manh/ban，应加强 evac/shove

### E. `SYN_15448` — unlock_gated + pack 恰低于 sticky @50–63

- `livelock_mode=off unlock_gated=1` n=8 pack=**144** near≥100
- fuse×2 但 hits 不过 1；pack&lt;150 进不了 corridor；AI detect 被关
- **根因：** SH-lite unlock 图落在 fuse 有、sticky 无的缝隙

## 3. 改进意见（门控 `is_synth∧dense/serial`；不动 endgame hold / LTH Manh / ban / SH unlock_gated 开关本身）

### P0 — corridor sticky 去掉 / 放宽 `n_same`（主打 19790）

```
12 < rem ≤ 30 ∧ pack ≥ 150 ∧ hits ≥ 2
  → sticky ban=4000   # 不再要求 n_same≥2
```

- 深 mid / late-mid 仍保留 `n_same≥2` 防 15543
- kill-switch 可拆：`GREED_MID_CORRIDOR_STICKY_NO_NSAME`

### P1 — plateau hits 抗微进度（主打 19951）

同 done 高原：若 `0 < Δdone ≤ 3` 且 `pack≥150` 且仍在 mid fuse 窗，**不重置** `mid_pack_fuse_hits`（或 hits 衰减而非清零）。

备选更窄：`hits≥1 ∧ pack≥150 ∧ 20<rem≤30 ∧ fuse_n_same_done≥2` 也 sticky。

### P2 — sticky 后强制开路（主打 16620）

sticky 触发后额外：
1. 对 lead `path[0..2]` 上非 lead 占用者 `_serial_shove_blocker` + home escape ttl≥500  
2. 若 `since_unload≥400` 且 lead 在 far-rim：允许一次性 lead↔nxt swap retreat  
3. 不改 ban 时长语义

### P3 — rem=1 multi-blocker 清廊（主打 14228）

不改 `GREED_LAST_TASK_*` 阈值；在 hold 窗内：
- 沿 keep_path 前 3 格**全部** idle/异 dest carrier 强制 home（现只清 path[0]）
- fallback 第 N≥3 次：强制换 lead 后再 OFF（避免同一 Sideswipe 空转）

### P4 — unlock_gated 低 pack sticky 缝（主打 15448）

```
unlock_gated ∧ pack ≥ 140 ∧ hits ≥ 2 ∧ rem > 20 ∧ n_same ≥ 1
  → sticky ban=3000
```

或仅 `is_synth ∧ unlock_gated ∧ done 同值 fuse≥2`。不改 `unlock_gated` 判定本身。

## 4. 实施序

1. **P0** corridor 去 n_same → 单测 19790 + 回归 15543/19439  
2. **P1** hits 抗微进度 → 19951  
3. **P2** sticky 后开路 → 16620  
4. **P3** last-task 多 blocker → 14228  
5. **P4** unlock 缝 → 15448  
6. hunt stop@10 / 全库

## 5. 不要动

- endgame hold / LTH Manh 阈值 / `GREED_LAST_TASK_BAN` 默认 / SH `unlock_gated` 进入条件  
- 用加长 wall/sim 冒充完成  
- 无门控全图 sticky
