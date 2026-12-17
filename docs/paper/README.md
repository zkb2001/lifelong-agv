# Academic Paper Drafts → Word（与当前可复现主栈对齐）

## 最终交付

| 文件 | 说明 |
|------|------|
| [`word/MeetingRH_Paper_EN.docx`](word/MeetingRH_Paper_EN.docx) | **英文正式稿**（推荐） |
| [`word/MeetingRH_Paper_ZH.docx`](word/MeetingRH_Paper_ZH.docx) | **中文正式稿**（推荐） |
| [`en/paper.md`](en/paper.md) / [`zh/paper.md`](zh/paper.md) | Markdown 源稿 |

## 当前主张清单（须与代码一致）

- 运行时策略：**RRSC** + **Meeting-RH** 会商
- 学习模块：**StageNet** (`stage_selector_v1`) + **FACN-K** (`facn_k_v1`)；默认关 RuleNet/CGPN/Transformer
- 密集图：**合法单步串行恢复**（无瞬移）
- **SH01–40**：40/40 VALID；avg_sim **1786**；avg_wall **13.0s**
- vs 历史 noFACN：墙钟约 **−6.3s/图**；sim 混合（20↑/20↓，SH17 主导）
- **SH01–20** 当前切片：avg_sim **2404**；avg_wall **15.4s**（SH17=11739/80.1s；ex-SH17≈1913/12.0s）
- **SYN 10k**（RRSC）：easy/mid 100% full100；hard **3317/3333**；总体 **9984/10000**；avg_sim **1844.7**；avg_wall **14.4s**
- **SYN 分层基线**（seed=0，n=30/tier，wall=900）：ECBS hard **1/30**、Hier **3/30**；同样本 RRSC **30/30**
- **SYN 10k FACN 降级**（`full` vs `no_facn`）：easy sim **847.5 vs 1053.0**（−19.5%）；总体 sim **1864.5 vs 1930.4**（−3.4%）；full100 **9989 vs 9988**；mid/hard sim 基本不变；墙钟 full **11.5s** vs no_facn **10.5s**（本轮 FACN 不降墙钟）
- SH01–20 经典 ECBS/Hier 行：沿用既有基准跑分；SYN 分层样本为本轮同机新跑
- **禁止**再写无法复核的 “FACN v2 −5.8% avg_sim”

证据文件：

- `greed_coop_mcts/results/sh01_40_post_refactor_summary.json`
- `greed_coop_mcts/results/SH01_40_METHOD_COMPARE.md`
- `greed_coop_mcts/results/bench_10k_post_refactor.jsonl`（及 summary）
- `greed_coop_mcts/results/bench_10k_baselines_tiers.jsonl` / `_summary.json`

## 重新生成 Word

```bash
cd docs/paper
python build_word_expanded.py
```

依赖：`python-docx`。

## 仍待投稿前补强（未在本轮完成）

1. LaCAM* / 正式 RHCR-ECBS 等同机近年基线（已有 PIBT/M0/PP/ECBS/Hier 的 SYN 分层样本）  
2. ~~完整 leave-one-out 数值表（替换 “↓”）~~ → FACN/serial 同机表已写入 `greed_coop_mcts/results/ablation/FACN_SERIAL_ABLATION.md` 与 paper §5.3；StageNet/PGCP/PGFA 仍沿用 Report-2  

3. 多种子 / 更长任务流 / 更大 SYN 基线样本  
4. 压低 SH17 串行代价后的主表更新  
5. 按目标会议官方双栏模板微调格式  

说明：本仓库稿件已与当前主栈对齐（含 SYN 10k + 分层基线），适合作为 **CISC7298 终稿底稿 / 技术报告**；顶会全文仍需完成上表补强项。
