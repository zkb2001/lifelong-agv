# VI hunt v2 — LTH timed-fallback 后仍 done=99 深析

Probe: `wall=90 sim=25000`, `GREED_SKIP_TRAJ=1 PYTHONHASHSEED=0 GREED_LIVELOCK_MODE=full` FACN ckpt.  
**未改** `solve.py`。原始结果: `vi_diag_v2_probe.jsonl` / `vi_diag_v2_probe_summary.json`。

## 0. Hunt 底数

| id | hunt done | hunt sim | hunt wall |
|---|---:|---:|---:|
| SYN_10096 | 99 | 80000 | 141.13 |
| SYN_10402 | 99 | 80000 | 133.68 |
| SYN_11236 | 99 | 80000 | 171.23 |
| SYN_11240 | 99 | 80000 | 170.51 |
| SYN_11605 | 99 | 80000 | 93.40 |
| SYN_11987 | 99 | 80000 | 98.88 |
| SYN_12258 | 99 | 80000 | 161.61 |
| SYN_12520 | 99 | 80000 | 84.10 |
| SYN_13189 | 99 | 80000 | 120.49 |
| SYN_13487 | 99 | 80000 | 128.75 |

本轮 probe 10/10 仍 **done=99 @ sim=25000**（与 hunt 一致，非 wall 不够）。

## 1. Default probe 事件计数

| id | freeze_t | adv# | evac# | fb# | EU# | eON# | sON/sOFF | coarse cluster | last dbg (coarse) |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| 10096 | 2872 | 217 | 0 | **0** | 0 | 2 | 2/1 | ghost-advance | Prowl@(6,1) path=15 nxt=None |
| 10402 | 2627 | 219 | 0 | **0** | 0 | 2 | 2/1 | ghost-advance | Optimus@(12,20) path=3 nxt=None |
| 11605 | 6276 | 179 | 0 | **0** | 1@90 | 1 | 3/2 | ghost-advance | Ironhide@(9,20) path=3 nxt=None |
| 12520 | 2193 | 223 | 0 | **0** | 0 | 2 | 2/1 | ghost-advance | Jazz@(13,17) path=4 nxt=None |
| 13189 | 4037 | 205 | 0 | **0** | 0 | 3 | 3/2 | ghost-advance | Bumblebee@(15,20) path=18 nxt=None |
| 11236 | 2524 | 0 | 220 | **0** | 0 | 2 | 2/1 | path0-seal | TB@(17,13) nxt=Optimus |
| 11240 | 2872 | 0 | 217 | **0** | 0 | 2 | 2/1 | path0-seal | Optimus@(10,5) nxt=Prowl |
| 11987 | 2820 | 0 | 217 | **0** | 0 | 2 | 2/1 | path0-seal | Optimus@(15,10) nxt=Bumblebee |
| 13487 | 2639 | 0 | 219 | **0** | 0 | 2 | 2/1 | path0-seal | Jazz@(10,20) nxt=Sideswipe |
| 12258 | 6500 | 0 | 156 | **3** | 1@90 | 2 | 5/4 | fallback-rehold | Hound npos=3 nxt=Jazz/Smokescreen |

要点：
- **9/10 地图 `last-task-fallback` 一次都没打出**（含 FALLBACK_TICKS=200 消融）。
- 唯一打出 fallback 的是 **12258**（age=600 三次），且 **ban 后硬 hold 再进**。
- pad_who 尾部几乎全是 `None`；问题不是占 pad，是 **喉口/近 pad 微振荡 + hold_age 被刷掉**。

## 2. Ablation（10096 / 11240 / 12258）

| id | default | HOLD=0 | FALLBACK_TICKS=200 |
|---|---|---|---|
| 10096 | VI@99，adv=217，fb=0 | **OK@3326**，EU@3299 | VI@99，adv=217，**fb=0**（与 default 同） |
| 11240 | VI@99，evac=217，fb=0 | **OK@3287**，EU@3275 | VI@99，evac=217，**fb=0** |
| 12258 | VI@99，fb×3@7542/8942/10342 | VI@99，**EU×24 thrash** | VI@99，fb×3@7142/8142/9142（更密，仍不成） |

结论：
- 缩短 `FALLBACK_TICKS` **无效**——不是阈值不够，是 **age 根本到不了阈值**。
- `HOLD=0` 能救振荡族（靠 rem=1 直接 `endgame-unstuck`），但 **12258 仍死**，且会把 12258 打成 unstuck OFF↔ON 抽搐。
- 因此 **不能** 用全局 `GREED_LAST_TASK_HOLD=0` 当 ship 方案（也会动摇「LTH 曾保护的」12258 动机路径，并与先前 11344 故事相反方向的风险需用更窄门控）。

## 3. 假设验证（hold-age 逐 tick 探针）

### H2 ✅ 主因（9/10）：`hold_age` 被微振荡刷零 → fallback 永不触发

10096 逐 tick：
```
(6,1) can_adv=True  → advance
(7,1) can_adv=False → (path[0] 瞬时被占 / 不可进)
每 2 tick why=move → age 重置为 0；age 峰值 = 1
```
11240 同构：`(10,5)↔(10,6)`，evac 与 advance 交替相位；coarse `serial-dbg`（每 500）几乎总抽到同一格 → 看起来像「鬼打墙静止」。

`stuck=0` + `moved=lead` + `fb=0` 的 coarse 画像 = **微振荡伪装成 ghost**，不是真·零位移。

### H1 ✅ 次因（12258）：fallback 触发后 hard-hold 再入

```
OFF (last-task-fallback) t=7542 age=600
→ ban=800
→ ON (endgame) @99 再入（_endgame_hold rem<=2 绕过 reenter cool）
→ 再 fallback @8942 / @10342
```
并行 RRSC 在 ban 窗内仍清不掉 Jazz/Smokescreen 封喉；HOLD=0 变成 EU×24 thrash。

### H3 ⚠️ 半真：path[0] seal / evac 无效 / 备用 pad

- 封喉侧（11236/11240/11987/13487/12258）：`endgame-last-evac` 打很多，blocker 不走。
- 但 **根因仍是 LTH 不放权**（age 被刷 / 或放权后再 hold），不是缺 evac 日志。
- 12258 `pads=[(12,3)]` 单 pad，alt-pad 空间本就小。

### H4 ⚠️ 修正：不是「_can_adv 真且完全无位移」

- coarse：adv 打印 + pos 不变 → 像 ghost。
- fine：有位移，但是 **±1 振荡、无净 Manh 进展**；`_can_adv` 随相位真/假翻转。

## 4. 失败模式分簇（更新）

| 簇 | 地图 | 机制 | fallback? |
|---|---|---|---|
| **A. rem=1 微振荡刷 age** | 10096,10402,11605,12520,13189,11236,11240,11987,13487 | lead ±1 抖；adv/evac 交替；`hold_age≤1` | 否 |
| **B. fallback→硬 hold 再封** | 12258 | age 能到 600；fb 后 ban=800；hard rem≤2 再 ON；喉口 idle 封死 | 是，无效 |

A 簇 coarse 又可分成 A1「dbg 抽到 free 相位」(原 ghost) / A2「dbg 抽到 seal 相位」(原 path0-seal)，**根因同一**。

## 5. 排序改进（精确门控）/ 不要动什么

### P0 — 让 timed-fallback 在振荡下也能触发（覆盖 A 簇 ~9 张）

**P0-A（首选）改 `hold_age` 重置语义**  
- **现在**：`last_task_hold_cell != lead_cur` → 重置（任意位移都算 progress）。  
- **改为**：仅当 **到目标 pad 的 Manh（或 BFS len）严格变好** 才重置；同 Manh 的左右抖 **不重置**。  
- Gate：`rem<=1` + `GREED_LAST_TASK_HOLD` + 已在 LTH 分支。  
- 预期：10096/11240 类在 ~600 tick 打出 fallback → 行为贴近 HOLD=0 的 EU@99 → OK。  
- 回归护栏：已 OK 的 11344/10361/… 应用同 seed 复测；SH 不进 synth LTH。

**P0-B（并联保险）净进展 watchdog**  
- Gate：`rem<=1` + serial + `since_unload>=400` + `min_manh_to_pad` 在 `T∈[400,600]` 内无改进 → 强制 `last-task-fallback`（即使 age 被刷）。  
- 与 P0-A 互补；T 默认对齐 `GREED_LAST_TASK_FALLBACK_TICKS`。

### P1 — 12258：fallback 后不要立刻硬 hold 回去

**P1-A `last-task-fallback` 专用 ban**  
- Gate：刚因 `last-task-fallback` OFF，且 `rem<=1`。  
- 行为：`serial_endgame_ban_until = now + max(800, 2500~4000)`，且 **在该 ban 内 `_endgame_hold()` 不得绕过** 再 ON（或 LTH 标志位 `last_task_gave_up` 禁止再 HOLD）。  
- 仍允许非 endgame 的 watchdog/stall serial（若需要），但 rem=1 硬 hold 禁止。

**P1-B rem=1 封喉升级**  
- Gate：`rem<=1` + path[0] idle 封 + `evac` 持续 `>=200` 仍同 blocker。  
- 行为：一次强力 `_evacuate_blockers` + 强制 fallback（不要只 shove/evac 空转）。

### P2 — 质量/可观测性

- rem=1 时 `serial-dbg` 附带 `hold_age/manh/can_adv`（否则 500-tick 采样会再误判 ghost）。  
- alt-pad：仅当 `len(pads)>=2` 且主接近 seal≥N 时切 pad（12258 单 pad 帮助有限）。

### 不要动（防 SH / 已修 OK 回归）

| 不要 | 原因 |
|---|---|
| 全局 `GREED_LAST_TASK_HOLD=0` | 10096/11240 会好，但 12258 thrash；且否定 LTH 设计 |
| 只改 `FALLBACK_TICKS`（200/600） | age 到不了阈值，无效 |
| 放宽 `_endgame_hold` 到 rem≤5 / done≥95 | 历史 10079 管抽回归 |
| 动 mid-pack `pack>=120` / watchdog `rem>8` | 已修 10613/11260 等；与本批 99 无关 |
| 动 `_mid_serial_throat_ok` / SH 路径 | SH 隔离门控必须保留 |
| 永久 LTH 无 fallback | 已证实 7× late-99 回归 |
| 在 rem=1 大面积 `serial-lead rotate` | n_carry=1 无意义，易抖 |

## 6. 建议落地顺序

1. **P0-A**（Manh-progress 才重置 age）→ 复测本 10 VI + 回归包（11344,10361,10613,11260,10760,12755,11515,11015 + 若干 SH）。  
2. 若仍有 A 族残留 → **P0-B**。  
3. 专打 12258 → **P1-A**（fallback 后禁硬 hold 再入）。  
4. 再考虑 P1-B / P2。

## 7. 一句话结论

当前 `GREED_LAST_TASK_FALLBACK_TICKS=600` **逻辑在，门控被微振荡骗死**：9/10 的 `hold_age` 峰值≈1 故 fallback 从不开火；12258 能开火但 **hard-hold(rem≤2) 绕 cool 再入** 仍封死。下一步应改 **age 的 progress 定义 + fallback 后再入策略**，而不是关 LTH 或再拧 fallback 常数。
