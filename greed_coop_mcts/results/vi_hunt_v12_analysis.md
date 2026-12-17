# VI Hunt v12 — Deep Analysis (station no-step)

## 0. Context

- Station centers (pickup+dropoff) non-traversable; 6400 maps regenerated
- Full hunt: **9996 OK / 4 VI / 0 INVALID** (wall=700, sim=80000)
- Diag wall=420: `vi_diag_v12.json`

## 1. Per-map

### `SYN_12955` — `late_endgame_simcap`

- Hunt: done=**98**, sim=80000; diag: done=98 @wall=420
- serial ON endgame×3 + stall×67; OFF `endgame-unstuck`×**79**（清廊无效）
- rotate=78 thrash；sticky=0（已过 mid 窗）
- lead `Jazz (11,20)→(15,11)` path≈17 stuck↑，`nxt=Sideswipe` 堵 rim
- **末两单卡在 rim 对顶**，endgame 进了但破不了 path[0]

### `SYN_16491` — `early_stall`（fuse 无 sticky）

- done=**11** 高原；pack=154；fuse hits→14 仍 **sticky=0**
- rotate=0；livelock-AI×551
- lead `Bumblebee` 贴底 rim→卸货，`nxt=Ratchet`
- mid-pack-escalate 空转（ban=1600 无锁领先车）

### `SYN_18812` — `early_stall`（rotate thrash）

- done=**31**；pack=131；diag fuse_n=0 但 OFF mid-pack-escalate×56
- rotate=**109** 空转；livelock-AI×501
- lead `Mirage (10,1)→(12,3)` path=4，`nxt=None`（几何/站心挡路感）
- 撞满 wall=420

### `SYN_19347` — `early_stall`（fuse 无 sticky）

- done=**21** 高原；pack=157；fuse hits→15 **sticky=0**
- rotate=0；livelock-AI×349；撞 simcap
- lead `Ratchet` rim→`(12,3)`，偶发 `nxt=Jazz`

## 2. Root cause（关键）

当前 sticky 门控过窄（`solve.py` mid-pack-fuse）：

| 分支 | 条件 | 早期 VI 为何 miss |
|---|---|---|
| deep/late | `n_same≥2 ∧ pack≥160/165 ∧ rem` 带 | pack 常 150–157；n_same 不足 |
| corridor | `pack≥150 ∧ **12<rem≤30** ∧ hits≥2` | done=11/21 → **rem=89/79 ≫ 30** |
| unlock | `unlock_gated ∧ …` | 这 4 张 `unlock_gated=0` |

→ fuse 只 escalate+短 ban，**从不 sticky** → 无 force-rotate/column-clear 升级链。  
`12955` 是另一类：已进 endgame，**rem=2 rim 对顶**，unstuck/rotate 无效。

## 3. 修改方案（门控：`is_synth ∧ dense/serial`；不动 endgame hold / LTH Manh·ban / unlock_gated 进入条件）

### P0 — early-pack sticky 扩窗（修 16491/19347/18812）

Gate 新增：

```text
is_synth ∧ dense_maze ∧ mid_pack_fuse_hits≥2
∧ pack≥130 ∧ rem>30 ∧ done<40
→ sticky=1, ban≥4000
```

（补上「早中期高 pack」空洞；仍要求 futile≥3 的 fuse 路径。）

### P1 — path[0] / rim 对顶一次性 swap-retreat

Gate：`serial_mode ∧ sticky_or_endgame ∧ path[0] occupied ≥200 tick`  
→ lead stay；blocker 强制退 home 一步（shove 升级）；每 epoch ≤2 次。

覆盖：`12955` Sideswipe、`16491` Ratchet、`19347` Jazz。

### P2 — force-rotate 与 far-rim 解耦 + 无 sticky 时也可触发

现 rotate 依赖 `mid_serial_sticky_done`。早期 sticky=0 → rotate 链断（16491/19347 rot=0）。

改：

```text
(serial ∧ sticky_done==done ∧ since≥800 ∧ path0 blocked ∧ rot_n<3)
  OR  # early no-sticky fallback
(is_synth ∧ dense ∧ done<40 ∧ since≥1200 ∧ fuse_hits≥3 ∧ rot_n<3)
```

保留 rot≤3 + exhaust 清列。

### P3 — rem≤2 last-two 强制清廊（修 12955）

Gate：`is_synth ∧ rem≤2 ∧ stall≥400`  
→ 强制 endgame serial hold + path[:4] multi-evac + P1 swap-retreat；  
不放宽 LTH Manh/ban 数值。

### P4 — 回归

Priority smoke（full traj VALID）：  
`12955, 16491, 18812, 19347, 19790, 16620, 19951, 14228`  
再 hunt stop@10 / 全库。

## 4. 不要动

- 重新允许穿站心
- 放宽 endgame hold / LTH Manh·ban / unlock_gated 进入条件
- 加长 wall/sim 当主修法
