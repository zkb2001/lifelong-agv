# VI Hunt v8 — Deep Analysis

## 0. Applied (from v7 proposals)

- **P0** corridor sticky 去 `n_same`（pack≥150 hits≥2 rem∈(12,30]）
- **P1** fuse hits 抗微进度（Δdone≤3 不清 hits）
- **P2** sticky 后清 lead path[:3] → home
- **P3** rem=1 清 path[:3] + fallback≥3 skip lead
- **P4** `unlock_gated ∧ pack≥140 ∧ hits≥2 ∧ n_same≥1` sticky

## 1. Headline

| | v7 | v8 |
|---|---|---|
| unique | 10000 | **10000** |
| OK | 9995 | **9998** |
| VALID_INCOMPLETE | 5 | **2** |
| INVALID | 0 | **0** |

修好：`19951` / `14228` / `15448`（+既有 `11605`）。  
残留：**仅** `16620@61`、`19790@70`。凑不满 10 个 VI → 全库结束。

Smoke：护栏 `11605/15543/10760/19439=100`；`15448/14228/19951=100`；`19790=70`（sticky 已触发）；`16620=61`。

## 2. 残留 VI（同构：`sticky_ineffective`）

### `SYN_16620` @61

- sticky@**13800** hits=2 ban=5000（比 v7@18650 更早）
- **rotate=0**：lead 永远是 `Sunstreaker (14,1)→(12,3)`，`nxt=Ratchet` 反复堵 path[0]
- path 清廊 / park 未能拆掉 Ratchet 对顶；sticky 后退 serial 后仍同一结构

### `SYN_19790` @70

- sticky@**15300** hits=2 ban=4000（P0 成功触发）
- rotate=16 但仍高原；末态 lead 在远 rim `(4–5,1)`，`nxt=Ironhide/Megatron`
- sticky 后仍无 done↑ → 同属「ban 生效、几何死锁未破」

## 3. 改进意见（门控 `is_synth∧dense`；不动 endgame hold / LTH Manh·ban / unlock_gated）

### P0 — sticky 后强制 lead rotate（主打 16620 rotate=0）

```
sticky_done==done ∧ serial 再 ON ∧ since_unload≥400
  ∧ lead 仍在 far-rim ∧ path[0] 被占
  → 强制 serial-lead rotate（skip 旧 lead），并 shove 旧 nxt
```

kill-switch：`GREED_STICKY_FORCE_ROTATE`

### P1 — sticky 无效二次升级（主打两者）

若 sticky ban 结束后 `done` 未变且 pack≥150：
1. 再 sticky 一次（ban=5000），**且** `base_fleet_busy=1` 锁 lead  
2. 对 lead 所在列 / keep_path 上所有非 lead：home escape ttl≥800  
3. lead↔path[0] 允许一次性 swap-retreat（仅 sticky 二次窗）

### P2 — sticky 窗内 path[0] 对顶升级

现有 mid-corridor shove 不够时：
`since≥200 ∧ sticky_done==done ∧ nxt 占 path[0]` → `_serial_shove_blocker` 失败则把 nxt **直接** `escape_goal=home` 并 `force_stay.discard`，必要时 temporarily `desired[lead]=lead_cur` 让路。

### P3 — 回归护栏

`16620, 19790, 19951, 14228, 15448, 11605, 19439, 15543` + hunt stop@10

## 4. 实施序

1. **P0** sticky 后 force rotate → 单测 16620  
2. **P1** 二次升级 + 列清廊 → 16620/19790  
3. **P2** path[0] 对顶升级  
4. hunt stop@10 / 全库

## 5. 不要动

- endgame hold / LTH Manh·ban 默认 / unlock_gated 进入条件  
- 加长 wall/sim 冒充完成  
- 无门控全图 sticky
