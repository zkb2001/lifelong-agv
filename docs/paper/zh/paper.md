---
title: "面向终身多智体取送货的可解释车队并发控制：基于会商的混合规划"
authors: "匿名作者"
affiliation: "投稿准备稿（与当前可复现主栈对齐）"
bibliography: ../refs.bib
---

# 面向终身多智体取送货的可解释车队并发控制：基于会商的混合规划

**摘要：** 终身多智体取送货（Lifelong MAPD）要求在碰撞约束下持续分配并执行取货—送货任务。基于搜索的窗口求解器（如 RHCR 结合 ECBS）完成率高但墙钟时间昂贵；反应式方法（如 PIBT）速度快，却在容量为 1 的走廊中脆弱。本文提出 *Meeting-RH* 混合栈，运行时策略名为 **RRSC**（路权 → 阶段契约 → 优先级贪婪拍执行）：将慢变量——阶段位姿、优先级与短视窗提交——与快速冲突修复分离，并引入两个带几何门控的小型模仿学习模块。**StageNet** 在 FINAL / APPROACH / CLEAR 阶段间选择并输出优先级标量；**FACN**（默认绝对-$K$ 头，`facn_k_v1`）在喉带容量 $K_{\mathrm{TBC}}$ 之上预测运营并发度 $K$，且不改动路径代价。几何门控协议对应可复现失败模式；密集/高 pack 图上另有**合法单步**串行恢复，避免瞬移。在 SH01–40（每图约 100 任务）上，当前栈达到 **40/40 VALID 全完成**（avg\_sim 1786，avg\_wall 13.0s）。在难度分层的 SYN 10k 上，easy/medium 为 100% full100，hard 为 3317/3333（总体 9984/10000；avg\_sim 1844.7，avg\_wall 14.4s）。seed${=}0$ 分层样本（每档 $n{=}30$，wall${=}900$s）上，PIBT/M0/PP/ECBS/Hier 在 hard 上崩溃（$\le$3/30 full100），而 RRSC 保持 30/30。相对历史无 FACN 栈，SH01–40 平均墙钟约降 6.3s/图；相对分层 ECBS / Hier，墙钟低 1–2 个数量级。消融表明 StageNet 与走廊协议对难图完成至关重要；FACN 主要影响开阔大车队吞吐与墙钟。

**关键词：** 终身 MAPD；多智体路径规划；滚动视窗；模仿学习；车队规模；可解释协同

---

## 1. 引言

多智体路径规划（MAPF）要求共享图上多智体无碰撞路径 [@sharon2015cbs; @stern2019mapf]。仓储与分拣场景通常需要 *终身* 变体：任务流到来时智体反复接收新目标 [@ma2017mapd2; @li2021rhcr]。在终身 MAPD 中，规划器需同时处理任务进度、走廊容量与有限在线算力 [@chen2024scaling]。

实践中两大家族主导。**基于搜索**的方法（CBS/ECBS 及其终身封装）有效性强，但在多智体重规划下墙钟开销大 [@barer2014ecbs; @li2021rhcr]。**反应式**方法（如 PIBT）逐步决策、可扩展，却在窄喉与死胡同中退化 [@okumura2022pibt]。滚动视窗冲突消解（RHCR）仅在窗口内消解冲突 [@li2021rhcr]，但仍为联合搜索付费，且未显式学习异构几何下应允许多少智体保持忙碌。

本文针对终身 MAPD 控制中缺失的一轴：**运营并发度**——允许多少智体保持忙碌——以及 **阶段位姿**（直达最终目标、中间接近点，或清廊）。这些决策慢、可解释、适合小型监督模型；快速碰撞修复可保持算法化。

**贡献：**

1. **Meeting-RH / RRSC 双时间尺度。** 周期性（每 $H{=}12$ 拍，或停滞/无进展时）召开会商，协商阶段、优先级与窗口时空提交；会商之间按 RRSC 契约执行，配合空隙让行与可选焦点利他。
2. **FACN（车队激活与并发网络）。** 紧凑 MLP 由静/动态特征预测绝对并发类 $K$（默认 `facn_k_v1`；遗留 $\Delta$ 头仅作回退）；$K$ 门控认领。FACN **不**选择具体哪辆车忙碌。
3. **StageNet + ASA。** MLP 为 FINAL / APPROACH@$1/3$ / APPROACH@$2/3$ / CLEAR 打分并输出优先级；自适应阶段权威（ASA）依 $(n,\textit{near})$ 在网络与教师间切换。
4. **几何门控协议 + 合法串行恢复**，针对可复现失败与密集死锁，无地图标识符硬编码；串行模式只经既有合法一步通道。
5. **实证：** SH01–40 上 40/40 VALID；SYN 10k easy/mid/hard 上 9984/10000 full100；分层经典样本中 ECBS/Hier 随难度下降而 RRSC 不降；消融分离 StageNet/协议对完成率、FACN 对吞吐/墙钟的贡献。

需强调本栈相对 CBS **不完备**：采用有界视窗优先时空 BFS、启发式提交与必要时的串行恢复。收益是 VALID$\land$全量完成体制内的实用帕累托改进，而非最优性声明。

---

## 2. 相关工作

**最优与有界次优 MAPF。** CBS 在高层拆分冲突、在约束下重规划单智体路径 [@sharon2015cbs]。ECBS 用焦点搜索保证用户指定次优界 [@barer2014ecbs; @pearl1982focal]。它们支撑诸多仓储系统，但终身重规划代价高。

**优先与窗口规划。** 经典优先规划按序相对预约表规划 [@silver2005whca; @cap2015prioritized]。WHCA* 仅在窗口内提交 [@silver2005whca]。RHCR 将终身 MAPF 分解为窗口实例并每 $h$ 步重规划 [@li2021rhcr]。经验预热变体可加速相继查询 [@madar2022exrhcr]。本文会商也使用窗口，但显式协商 *阶段* 与 *并发度*，并在会商间廉价跟进。

**反应式终身求解器。** PIBT 用优先级继承与回溯做迭代 MAPF/MAPD [@okumura2022pibt]。学习增强的终身方法结合规划与 RL [@skrynnik2024follow; @damani2021primal]。我们保持学习模块小且门控，便于审计。

**车队规模与拥堵。** 竞赛分析突出并发、拥堵与短视等挑战 [@chen2024scaling]。FACN 针对运营 $K$ 而非采购智体：固定车队下允许多少子集认领工作。

**MAPD 形式化。** 终身取送货耦合分配与路由 [@ma2017mapd2; @liu2019lifelong]。评测采用类仓储 MAPD 流、FIFO 工位与顶点/交换冲突。

---

## 3. 问题形式化

设 $G=(V,E)$ 为四连通网格。车队 $A=\{a_i\}_{i=1}^{n}$ 执行终身取送货。每拍一格，可等待，可原地 $\pm 90^\circ$ 或 $180^\circ$ 旋转（本运动模型中各动作耗一拍）。禁止 **顶点冲突** 与 **边交换冲突**。取货站 FIFO，每站每拍至多一次取货。轨迹 **VALID** 当且仅当运动学、容量与冲突约束均满足。质量指标：$\textit{done}$（正确送达数）、$\textit{full100}$（全部完成）、$\textit{sim}$（最后送达仿真时间）、$\textit{wall}$（规划器墙钟）。

评测压力图 SH01–40（官方扩展套件）、SH01–20（经典搜索对照），以及按生成器配额均分的 SYN 10k（easy / mid / hard = 3333 / 3334 / 3333），异构 $n$ 与喉道几何，每图官方约 100 条任务流。

---

## 4. 方法：Meeting-RH / RRSC 混合栈

### 4.1 双时间尺度

**慢（会商）。** 触发条件：$t{=}0$；$t-t_{\mathrm{last}}\ge H{=}12$；stall$\ge 24$ 且 gap$\ge 8$；或密/疏无进展规则。会商内：(i) 构建路径缓存；(ii) ASA 选择 StageNet 或教师阶段；(iii) 区域软准入；(iv) 改写竞争目的地与垫区出口（含 FG-CEBI/E4）；(v) 优先级序 **窗口时空 BFS**，$W\in\{16,28\}$；(vi) 窗口修复；(vii) $10\le n\le 14$ 时双字典序合法化；(viii) 签发 TTL${=}16$ 的 `StageContract`。

**快（会商间，RRSC）。** 路权/交通引导 → 跟进提交头或航点 → 低优先级空隙让行；PGFA 在停滞/连败阈值触发时为单一焦点受益者清 BFS 前缀。竞争目的地与垫区出口亦每拍运行。

**串行恢复。** 当密集/高 pack 图上并行进度停滞时，选择 lead 做合法单步引流（经 `_apply_desired` / 在线校验），禁止瞬移与同拍多格。该模式是完备性意义上的应急通道，而非 CBS 替代。

相对 RHCR [@li2021rhcr]：我们并不每重规划周期对全部冲突调用完整联合窗口 MAPF；而是协商紧凑慢变量，依赖协议、局部修复与必要时的串行恢复。

### 4.2 容量与学习的几何门

**Multi-Band TBC** 由 $(n,\textit{near})$ 带给出静态基线 $K_{\mathrm{TBC}}$。**FACN** 将静态 $g\in\mathbb{R}^{10}$ 与动态 $x\in\mathbb{R}^{12}$ 拼接为 $\mathbb{R}^{22}$；默认头预测绝对 $K$ 类（`facn_k_v1`），遗留头预测 $\Delta\in\{-2,\ldots,+4\}$ 且 $K=\mathrm{clip}(K_{\mathrm{TBC}}+\Delta)$。**AFA** 依喉占用、同目的地簇与停滞/无进展裁剪升降，防抖动。认领服从 $K$；BFS 边代价不变。默认评测关闭 RuleNet / CGPN / Transformer。

### 4.3 StageNet

候选含 FINAL（目标格）、沿几何路径约 $1/3$ 与 $2/3$ 的 APPROACH，以及 CLEAR（附近低停留格）。智体特征 $x_a\in\mathbb{R}^{8}$ 编码归一化位姿、目标、曼哈顿距离、负载/分配状态、阻塞连败、区域占用/热度。MLP（$8{\to}64{\to}64$，ckpt `stage_selector_v1`）含打分/优先级头。训练为模仿学习（阶段交叉熵 + listwise 优先级 + 车队正则）。**ASA** 在网络噪声大的体制切回手工教师。

### 4.4 协议套件（概要）

各工具对应失败模式：竞争目的地门防同垫对冲；垫区出口与 FG-CEBI 强制先出后进；E4 粘性出口清卸货后 deg$\le 2$ 占位；进度脉冲在无进展时短暂降 $K$、加宽 $W$；PGFA 帮单一焦点防互让活锁；DLO 降低合法化哈希序抖动；区域准入软限制每瓦片 FINAL 密度。走廊向子集统称 **PGCP**。

![图 1. 方法总览](../figures/fig1_overview_zh.jpg)

*图 1. Meeting-RH / RRSC 栈：几何门、会商、拍执行与 FACN 对 $K$ 的反馈。*

![图 2. 会商生命周期](../figures/fig2_meeting_zh.jpg)

*图 2. 会商生命周期：预跟进 → 触发 → 输入 → 内部步骤 → 契约 → 返回。*

---

## 5. 实验

### 5.1 设置

**主套件：** (i) SH01–40，官方约 100 任务流；(ii) 按生成器难度分层的 SYN 10k。当前栈 `policy=rrsc`，`use_facn=True`，ckpt `facn_k_v1.pt` + `stage_selector_v1.pt`。复现：`PYTHONHASHSEED=0`、`GREED_SKIP_TRAJ=1`、CPU、每图子进程隔离。主对比要求 VALID 轨迹。

**经典对照：** (i) SH01–20 上 PIBT/M0/PP/ECBS/Hier 沿用既有基准跑分（未本轮重跑）；本文行来自 SH01–40 重测的 SH01–20 切片。(ii) seed${=}0$ 分层 SYN 样本，每档 $n{=}30$，wall${=}900$s，sim 上限 80k——ECBS/Hier 全量 10k 仍不可行。

### 5.2 主结果

**表 1.** SH01–20（官方 100）汇总。VALID$\land$full100 方法中 sim/wall 越低越好。† 未全完成图上的 sim 不可作“更快”解读。‡ SH17 在当前栈为 sim 11739 / wall 80.1s（串行恢复）；剔除 SH17 后本文 avg ≈ 1913 / 12.0s。

| 方法 | full100 | VALID | avg_done | avg_sim | avg_wall |
|------|---------|-------|----------|---------|----------|
| PIBT | 8/20 | 20/20 | 63.9 | 62811 | 40.5s |
| M0 | 4/20 | 20/20 | 44.6 | 942† | 1478s |
| PP | 1/20 | 7/20 | 32.4 | 848† | 1716s |
| ECBS | 20/20 | 20/20 | 100 | 7364 | 543s |
| Hier | 20/20 | 20/20 | 100 | 4018 | 1032s |
| **本文（当前）‡** | **20/20** | **20/20** | **100** | **2404** | **15.4s** |

**表 2.** SH01–40 当前栈 vs 历史 noFACN 汇总（均可复现于仓库 summary）。

| 设置 | full100 | VALID | avg_sim | avg_wall |
|------|---------|-------|---------|----------|
| noFACN（历史） | 40/40 | 40/40 | 1517 | 19.3s |
| **本文 RRSC+FACN-K** | **40/40** | **40/40** | **1786** | **13.0s** |

**表 3.** SYN 10k 按生成器难度（RRSC+FACN-K）。avg\_sim / avg\_wall 仅对 full100$\land$VALID 取均值。

| 难度 | maps | full100 | VALID | avg_done | avg_sim | avg_wall |
|------|------|---------|-------|----------|---------|----------|
| easy | 3333 | 3333/3333 | 3333/3333 | 100.0 | 847.5 | 12.2s |
| medium | 3334 | 3334/3334 | 3334/3334 | 100.0 | 1701.0 | 11.7s |
| hard | 3333 | 3317/3333 | 3331/3333 | 99.8 | 2991.1 | 19.2s |
| ALL | 10000 | 9984/10000 | 9998/10000 | 99.9 | 1844.7 | 14.4s |

**表 4.** SYN 分层经典样本（每档 $n{=}30$，seed${=}0$，wall${=}900$s）的 full100。同样本 RRSC（自全量 10k 日志折叠）每档均为 30/30（easy/mid/hard avg\_sim 883 / 1576 / 3211）。

| 方法 | easy | medium | hard | ALL |
|------|------|--------|------|-----|
| PIBT | 1/30 | 0/30 | 0/30 | 1/90 |
| M0 | 2/30 | 2/30 | 0/30 | 4/90 |
| PP | 0/30 | 0/30 | 0/30 | 0/90 |
| ECBS | 17/30 | 9/30 | 1/30 | 27/90 |
| Hier | 8/30 | 10/30 | 3/30 | 21/90 |
| **本文（同样本）** | **30/30** | **30/30** | **30/30** | **90/90** |

**讨论。** (i) 相对 ECBS/Hier，当前栈在 SH01–20 上保持 20/20 VALID 全完成，墙钟约 15s 对 543–1032s；sim 仍明显低于 ECBS/Hier，但相对早期冻结点（约 1708/~28s）因 SH17 串行恢复而抬高——我们显式披露而非掩盖。(ii) 在 SH01–40 上，相对 noFACN 的稳健收益是 **墙钟**（约 −6.3s/图，34/40 图更快），sim 为 20 更好 / 20 更差（均值差主要来自 SH17）。我们不再主张无法复核的 “FACN −5.8% avg\_sim”。(iii) SYN 10k 上完成率经 medium 仍近乎完美，hard 仍高；makespan 随难度上升。(iv) 分层样本上，窗口 ECBS/Hier 随难度急剧下降而 RRSC 保持 30/30；PIBT/M0/PP 极少完成——低 sim 伴随近 900s 墙钟通常是超时而非成功。

### 5.3 消融

**表 5.** 同机 FACN-K / 串行 leave-one-out（`facn_k_v1`，RRSC）。SYN30 = seed-0 分层每档 $n{=}30$。SH40 avg_sim 仅对 full100（本战役 SH17 未全完成——见注）。

| 变体 | SH40 full100 | SH 除17 avg sim | SYN30 easy sim | SYN30 ALL full100 / sim |
|------|--------------|-----------------|----------------|-------------------------|
| full | 39/40 | 1531 | 883 | 90/90 / 1886 |
| no_facn | 39/40 | 1610 | 1140 | 90/90 / 1971 |
| no_serial | 39/40 | 1570 | 859 | 90/90 / 1876 |
| no_facn_no_serial | 38/40 | 1659 | 1119 | 90/90 / 1963 |

FACN 主要提升**开阔/易图吞吐**（SYN easy 样本 avg_sim −22.5%；SH 除17 配对 mean $\Delta$sim(no_facn$-$full)${=}+79$，21/39 图无 FACN 更差；SH20 741$\to$860）。串行主要保护**病理密图完成率**：SH17 有串行可达 done 98–99，无串行卡在 80；`no_facn_no_serial` 另丢 SH39。Report-2 leave-one-out 仍成立：关 StageNet 则 SH10/17 崩至 done 60/32；关 PGCP 则 SH10/11/12/17 掉完成；关 PGFA 可毁 SH17（done 20）。默认栈仍关闭全局方向场 / RuleNet。

**表 5b.** SYN 全量 10k 降级（`GREED_DOWNGRADE=facn`；`facn_serial_ablation_syn10k.jsonl`）。avg\_sim 仅对 full100。

| 变体 | easy sim | mid sim | hard sim | full100 | ALL avg\_sim | ALL avg\_wall |
|------|----------|---------|----------|---------|--------------|---------------|
| full | 847.5 | 1700.2 | 3049.3 | 9989/10000 | 1864.5 | 11.5s |
| no\_facn | 1053.0 | 1700.2 | 3041.6 | 9988/10000 | 1930.4 | 10.5s |

全量 10k 上，FACN 将 easy avg\_sim 从 1053 降到 848（−19.5%），总体从 1930 降到 1865（−3.4%）。mid 不变；hard 基本持平。完成率相同（9989 vs 9988）。本轮墙钟并未因 FACN 变好（11.5s vs 10.5s）。

![图 3. StageNet](../figures/fig3_stagenet_zh.jpg)

*图 3. StageNet 输入输出（8 维智体状态；ASA 为外部门）。*

![图 4. FACN](../figures/fig4_facn_zh.jpg)

*图 4. FACN 输入输出：静态 $g$ 与动态 $x$ → $K$（默认绝对-$K$ 头；AFA 裁剪）。*

### 5.4 为何窗口 BFS 优于串行 M0 A*

二者虽都触及搜索，但 M0 在分配时反复运行相对稠密预约表的 **全视界时空 A***。Meeting-RH 多数时间契约跟进；会商仅在 $W$ 内调用 **优先序时空 BFS**。调用频率、搜索深度与冲突抖动均下降——即使栈中仍有“搜索”，墙钟差距亦可解释。

---

## 6. 局限与效度威胁

本栈相对 CBS 不完备；病理地图可能失败。串行恢复可抬高个别图（如 SH17）的 sim/wall。FACN 跨地图族留出泛化仍有限。协议需维护并可能相互作用。压力图非完整工业数字孪生。结果固定种子与 CPU；GPU 仅离线训练。表 1 的经典行沿用既有 SH01–20 跑分；表 4 为 90 图分层样本而非 ECBS/Hier 全量 10k。SYN 残余失败集中在 hard（16 张非 OK）。

---

## 7. 结论

本文提出 Meeting-RH / RRSC：面向终身 MAPD 的可解释混合方法，将几何门控协议与两个小网络——StageNet（阶段/优先级）与 FACN（运营并发 $K$）——耦合，并在密集场景辅以合法串行恢复。实证上，该方法在 SH01–40 上 40/40 VALID，SYN 10k 上 9984/10000 full100，分层经典样本上 90/90（而 ECBS/Hier 在 hard 崩溃），墙钟显著优于无 FACN 与强搜索基线。未来工作包括：压低 SH17 类串行代价、更强的留出并发学习、与 anytime 窗口搜索的更紧集成 [@li2021mapflns]，以及更丰富的运动学模型 [@chen2024scaling]。

---

## 参考文献

1. Sharon, G., Stern, R., Felner, A., & Sturtevant, N. R. (2015). Conflict-based search for optimal multi-agent pathfinding. *Artificial Intelligence*, 219, 40–66.

2. Barer, M., Sharon, G., Stern, R., & Felner, A. (2014). Suboptimal variants of the conflict-based search algorithm for the multi-agent pathfinding problem. *SoCS*.

3. Okumura, K., Machida, M., Défago, X., & Tamura, Y. (2022). Priority inheritance with backtracking for iterative multi-agent path finding. *Artificial Intelligence*, 310, 103752.

4. Ma, H., Li, J., Kumar, T. K. S., & Koenig, S. (2017). Lifelong multi-agent path finding for online pickup and delivery tasks. *AAMAS*.

5. Li, J., Tinka, A., Kiesel, S., Durham, J. W., Kumar, T. K. S., & Koenig, S. (2021). Lifelong multi-agent path finding in large-scale warehouses. *AAAI*, 35(13), 11272–11281.

6. Madar, N., Solovey, K., & Salzman, O. (2022). Leveraging experience in lifelong multi-agent path finding. *SoCS*.

7. Silver, D. (2005). Cooperative pathfinding. *AIIDE*.

8. Stern, R., et al. (2019). Multi-agent pathfinding: Definitions, variants, and benchmarks. *SoCS*.

9. Pearl, J., & Kim, J. H. (1982). Studies in semi-admissible heuristics. *IEEE TPAMI*.

10. Chen, Z., et al. (2024). Scaling lifelong multi-agent path finding to more realistic settings. *SoCS*.

11. Skrynnik, A., et al. (2024). Learn to follow: Decentralized lifelong multi-agent pathfinding via planning and learning. *AAAI*.

12. Li, J., et al. (2021). Anytime multi-agent path finding via large neighborhood search. *IJCAI*.

13. Liu, M., Ma, H., Li, J., & Koenig, S. (2019). Task and path planning for multi-agent pickup and delivery. *AAMAS*.

14. Sartoretti, G., et al. (2019). PRIMAL: Pathfinding via reinforcement and imitation multi-agent learning. *IEEE RA-L*.

15. Höenig, W., et al. (2018). Trajectory planning for quadrotor swarms. *IEEE TRO*.

---

## 附录 A. FACN 特征表

**静态 $g\in\mathbb{R}^{10}$：** $n$、自由格、near_pad_deg2、取货点数、卸货点数、密度、空闲池比、$K_{\mathrm{TBC}}$、区域自由均值/最大（按代码归一化）。

**动态 $x\in\mathbb{R}^{12}$：** 忙碌、空闲、剩余、完成率、停滞、平均提交 $H$、修复次数、冲突热度、区域占用、目的地门数、同目的地簇、喉占用。

## 附录 B. 可复现性

入口：`python -m greed_coop_mcts`，`policy=rrsc`，`use_facn=True`；权重 `facn_k_v1.pt` 与 `stage_selector_v1.pt`。SH01–40 汇总：`greed_coop_mcts/results/sh01_40_post_refactor_summary.json`；方法对比：`SH01_40_METHOD_COMPARE.md`。会商常数：`MEET_H=12`，`MEET_W\in\{16,28\}`。
