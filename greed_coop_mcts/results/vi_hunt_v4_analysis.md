# VI hunt v4 — mid-pack fuse + rem>10 后深析

Probe: `wall=240 sim=80000`, `GREED_SKIP_TRAJ=1 PYTHONHASHSEED=0 GREED_LIVELOCK_MODE=full` FACN.  
原始: `vi_hunt_stop10_v4.jsonl` / `vi_diag_v4.json`。

## 0. Hunt 底数

| metric | v3 | v4 (本轮) |
|---|---:|---:|
| finished | 10000 | 10000 |
| OK | 9997 | **9998** |
| VALID_INCOMPLETE | 3 | **2** |
| INVALID / ERROR | 0 / 0 | 0 / 0 |
| stop@10 VI | false | false（全库不足 10） |

v3 残留 `15543@50 / 16620@88 / 19951@80` → v4 **全部 OK**（fuse + rem>10 escalate）。

| id | hunt done | hunt sim | hunt wall | diag retest |
|---|---:|---:|---:|---|
| SYN_19439 | 83 | 28942 | 240.02 | VI@83 sim=28313 wall=240.05（稳定复现） |
| SYN_19790 | 79 | 31390 | 240.04 | **OK@100** sim=24068 wall=230.85（墙时竞态） |

## 1. 共同画像

两图都是 `regime=hard`、`dense_maze=1`、extreme pack（163 / 152）、FACN `k0=3`。  
主循环仍是：

```
stall/watchdog ON → mid-pack-escalate OFF@since≈800
  →（×3 同 done）mid-pack-fuse ban=1600
  → ban 窗内 parallel + stall-recover evacuate
  → ban 到期立刻再 ON → 重复
```

fuse **有效**：19439 在 `done=55` fuse 后 ban 窗内跳到 **83**；19790 在多次 escalate/fuse 后最终能进 endgame。

## 2. SYN_19439 — 真残留（同 dest 三车堵喉）

- ON: stall×12 + watchdog×4；OFF: mid-pack-escalate×16；fuse×5；rotate×23；livelock×171
- 高原：`55×224`、`83×212`、`54×161`（log 频次代理）
- 尾部 `serial-dbg`：**3 carriers 全去 Suzhou**，lead 在 `(15,19)/(15,20)`，`path=8~9`，`pad_who=None`，`nxt` 常被 Optimus/Trailbreaker/Sideswipe 轮流封
- tube-squat：Optimus 反复 shove/mid-hold，**清不开**
- 关键证据：
  - fuse@16850（done=55）→ 下一 ON@19348 已是 **done=83** → ban 窗 parallel 能砍任务
  - fuse@22550 / @27350（done=83）ban 窗内 `stall-recover released=0`，**零进度** → 不是 ban 没生效，是 **83 处同 dest 堆叠 + 边廊几何** 并行也卸不动
  - ban 到期几乎**贴着**再 ON（e.g. fuse@22550 ban→24150，watchdog ON@24150）→ 墙时被 futile serial 吃掉

**主因**：mid 同目的地多 carrier 串行轮转无效；fuse 时间窗在 83 不够强 / 并行抽吸不够狠。  
**非因**：endgame/LTH（从未到 rem≤10）；pad 被占（pad_who 恒 None）。

## 3. SYN_19790 — 墙时近 OK（非结构死锁）

- hunt VI@79；同配置 diag **OK@100**（还剩 ~9s 墙时）
- 关键路径：`escalate@82` → `stall-recover@23198 released=1` → 快速 `90→91→98→99→100`
- fuse 只打出 1 次（done=70）；之后 escalate 仍帮助抬进度
- **归类**：timing / wall-race，不是稳定结构 VI。优先别用延 wall 当 fix；可用更早的 mid 抽吸降低方差。

## 4. 改进意见（门控：`is_synth ∧ dense/serial`；不动 endgame hold / LTH Manh / ban / SH unlock_gated）

### P0 — 同 done 高原 sticky mid-ban（主打 19439）

现状：fuse 后 `ban=1600` 到点即清，stall/watchdog 立刻再进。  
建议：

- 同一 `done` 上 fuse 累计 ≥2：`mid_serial_ban_until = now + 4000~6000`，且 **仅 done↑ 清 ban**（或 min(剩余墙时, 6000)）
- env：`GREED_MID_PACK_STICKY_BAN`（默认 on）
- 风险：ban 过长可能拖慢本可串行推进的图 → 必须 sticky 只在 fuse≥2 同 done 触发；done↑ 立即清

### P1 — 同 dest 多 carrier 硬停靠（mid）

当 `n_carry≥2` 且 ≥2 车 `destination==lead.dest`：

- 只留 1 个 lead 走 serial / 或 ban 窗内只放行 Manh 最小者
- 其余同 dest carrier：`escape_goal=home`，`escape_ttl≥300`，并从 keep_path 撕开（加强现有 `GREED_MID_PARK_CARRIERS`）
- env：`GREED_MID_SAME_DEST_PARK`
- 针对 19439 dbg 的 Suzhou×3

### P2 — ban 窗加强 evacuate（不靠再进 serial）

fuse/sticky ban 期间：

- 周期性 `_evacuate_blockers(ttl≥160)` + 释放 approacher
- `base_fleet_busy` 可临时升到 2（仅 mid ban 窗）帮助并行抽任务——需 A/B，避免回到 pack thrash
- env：`GREED_MID_BAN_DRAIN`

### P3 — 19790 方差：更早 stall-recover 抽吸

`rem∈(10,25] ∧ pack≥140 ∧ unlock_noprog≥N` 时提前 hard stall-recover（仍尊重 mid ban：ban 中只 evacuate 不 ON serial）。  
目标：把 19790 从 ~231s 均值再压一点，降低 hunt wall=240 抖动。

### 明确不做

- 不加长 wall/sim 当「修好」
- 不松 endgame soft/hard hold、LTH Manh age、last-task ban、SH `unlock_gated`
- 不把 stations 当 walls

## 5. 建议落地顺序

1. **P0 sticky ban** + **P1 same-dest park**（直接打 19439 稳定 VI）  
2. 单图验证 19439 / 回归 15543·16620·19951 + 若干 late-99 guards  
3. 再 hunt stop@10 或全 10k；若只剩 19790 类抖动，再上 P3
