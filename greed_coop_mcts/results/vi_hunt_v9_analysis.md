# VI Hunt v9 — Deep Analysis

## 0. Applied

- Online validity: OOB / `move_blocked` wall / coll / swap / no-jump / no move+turn / pickup-unload dwell
- Sticky re-enter after ban (no permanent mid-serial lock)
- Force-rotate ≤3 + exhaust → column evacuate + reset cycle
- Full-traj smoke: priority maps `VALID ok` (mode=full)

## 1. Headline

| | v8 | v9 |
|---|---|---|
| unique | 10000 | **10000** |
| OK | 9998 | **9998** |
| VI | 2 | **2** |
| INVALID | 0 | **0** |

残留仍是 `16620` / `19790`，但完成度上升：hunt `70/76`；diag（同 wall）`88/76`。  
全库 **0 INVALID**。

## 2. Taxonomy（均为 sticky_ineffective + VALID）

### `SYN_16620`

- sticky×3：@61 → @70 → @70(up=1)；diag 最终 **done=88** rem=12
- **rotate=0**（force-rotate 条件未持续满足 / 被 cool 限制）
- 末态 lead `Megatron (14,2)→(12,3)`，`nxt=Ironhide` 堵喉
- 墙钟耗尽时已接近 late-mid（rem=12）

### `SYN_19790`

- sticky×3：@70 → @76 → @76(up=1)；最终 **done=76**
- rotate=30 仍高原；lead 远 rim，`nxt=Bluestreak`
- pack=152 走廊 sticky 已触发，几何死锁未破

## 3. 改进意见（门控不变；不动 endgame hold / LTH Manh·ban / unlock_gated）

### P0 — rem≤15 时把 sticky 高原并入 soft-endgame 清廊

`16620` 已到 rem=12 仍 mid-pack thrash。  
Gate：`is_synth∧dense∧rem≤15∧sticky_done==done` → 强制 `_endgame_active` 式 serial hold + path[:3] multi-evac（不放宽 LTH 阈值）。

### P1 — sticky 窗内 path[0] 对顶一次性 swap-retreat

`nxt` 占 path[0] ≥200 tick：lead stay，nxt 强制退到 home 方向一步（已有 shove 不够时升级）。

### P2 — force-rotate 与 rim 解耦

`16620 rotate=0`：去掉必须 far-rim 的条件，改为  
`sticky_done==done ∧ since≥800 ∧ path[0] blocked ∧ rot_n<3`。

### P3 — 回归

`16620, 19790, 19951, 14228, 15448, 11605, 19439, 15543` + hunt stop@10  
优先图必须 **full traj VALID**。

## 4. 不要动

- 把卸货站中心重新加入 `move_blocked`（已验证会把多图打回 done≈0）
- 加长 wall/sim 冒充完成
- endgame hold / LTH Manh·ban / unlock_gated 进入条件
