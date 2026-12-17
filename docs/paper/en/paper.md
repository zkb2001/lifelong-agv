---
title: "Explainable Fleet Concurrency Control for Lifelong Multi-Agent Pickup and Delivery via Meeting-based Hybrid Planning"
authors: "Anonymous Authors"
affiliation: "Under preparation for submission (aligned to current reproducible stack)"
bibliography: ../refs.bib
---

# Explainable Fleet Concurrency Control for Lifelong Multi-Agent Pickup and Delivery via Meeting-based Hybrid Planning

**Abstract.** Lifelong multi-agent pickup and delivery (MAPD) requires continuously assigning and executing pickup–delivery tasks under collision constraints. Search-based windowed solvers such as RHCR with ECBS can achieve high completion rates but incur large wall-clock cost, whereas reactive methods such as PIBT are fast but fragile in capacity-1 corridors. We propose a *Meeting-RH* hybrid stack whose runtime policy is **RRSC** (road-rights → stage contract → priority-greedy ticks): slow variables—stage pose, priority, and short-horizon commits—are separated from fast conflict repair, with two small imitation-learned modules under geometry gates. **StageNet** selects among FINAL / APPROACH / CLEAR and emits a priority scalar; **FACN** (default absolute-$K$ head, `facn_k_v1`) predicts operational concurrency $K$ on top of throat-band capacity $K_{\mathrm{TBC}}$ without modifying path costs. Geometry-gated protocols address reproduced failure modes; dense / high-pack maps additionally use a **legality-preserving serial recovery** mode (one-step desires only; no teleport). On SH01–40 (~100 tasks/map), the current stack reaches **40/40 VALID full completion** (avg\_sim 1786, avg\_wall 13.0s). On a difficulty-stratified SYN 10k suite it reaches 100% full100 on easy/medium and 3317/3333 on hard (overall 9984/10000; avg\_sim 1844.7, avg\_wall 14.4s). A seed-0 stratified sample ($n{=}30$/tier, wall${=}900$s) shows PIBT/M0/PP/ECBS/Hier collapsing on hard ($\le$3/30 full100) while RRSC keeps 30/30. Versus a historical noFACN stack, average wall-clock on SH01–40 improves by about 6.3s/map; versus hierarchical ECBS / Hier, wall-clock is 1–2 orders of magnitude lower. Ablations show StageNet and corridor protocols are critical for hard-map completion, while FACN mainly affects open-fleet throughput and wall-clock.

**Keywords:** Lifelong MAPD, Multi-Agent Path Finding, Rolling Horizon, Imitation Learning, Fleet Sizing, Explainable Coordination

---

## 1. Introduction

Multi-Agent Path Finding (MAPF) asks for collision-free paths for multiple agents on a shared graph [@sharon2015cbs; @stern2019mapf]. Automated warehouses and sortation centers typically require the *lifelong* variant: agents repeatedly receive new goals as tasks stream in [@ma2017mapd2; @li2021rhcr]. In lifelong MAPD, planners must jointly handle task progress, corridor capacity, and limited online compute [@chen2024scaling].

Two families dominate practice. **Search-based** methods (CBS/ECBS and their lifelong wrappers) offer strong validity but scale poorly in wall-clock when replanning many agents [@barer2014ecbs; @li2021rhcr]. **Reactive** methods (e.g., PIBT) decide one step at a time and scale, yet degrade in narrow throats and dead-ends [@okumura2022pibt]. Rolling-horizon collision resolution (RHCR) interpolates by resolving conflicts only inside a window [@li2021rhcr], but still pays for joint search in that window and does not explicitly learn *how many* agents should remain busy under heterogeneous geometry.

This paper targets a missing axis of lifelong MAPD control: **operational concurrency**—the number of agents allowed to remain busy—together with **stage pose** (whether an agent should drive to its final goal, an intermediate approach cell, or clear a corridor). These decisions are slow, explainable, and amenable to small supervised models, while fast collision repair can remain algorithmic.

**Contributions.**

1. **Meeting-RH / RRSC dual timescales.** Periodically (every $H{=}12$ ticks, or on stall/no-progress), a meeting negotiates stages, priorities, and windowed space-time commits; between meetings, RRSC ticks follow contracts with gap yielding and optional focal altruism.
2. **FACN (Fleet Activation & Concurrency Network).** A compact MLP predicts absolute concurrency class $K$ by default (`facn_k_v1`; legacy $\Delta$-head is fallback only); $K$ gates claiming. FACN does *not* select which agent is busy.
3. **StageNet + ASA.** An MLP scores FINAL / APPROACH@$1/3$ / APPROACH@$2/3$ / CLEAR and a priority; Adaptive Stage Authority (ASA) chooses network vs. teacher from $(n,\textit{near})$.
4. **Geometry-gated protocols + legal serial recovery** addressing reproduced failures and dense deadlocks without map-id hardcoding; serial mode uses only the existing legal one-step apply/validate path.
5. **Empirical evidence** on SH01–40 (40/40 VALID), SYN 10k easy/mid/hard (9984/10000 full100), and a stratified classical sample where ECBS/Hier degrade with regime difficulty while RRSC does not; ablations isolate StageNet/protocols for completion and FACN for throughput/wall.

We emphasize that the stack is **incomplete** relative to CBS: it uses bounded-horizon prioritized space-time BFS, heuristic commitments, and serial recovery when needed. Gains are practical Pareto improvements inside the VALID$\land$full-completion regime, not optimality claims.

---

## 2. Related Work

**Optimal and bounded-suboptimal MAPF.** CBS splits conflicts at a high level and replans single-agent paths under constraints [@sharon2015cbs]. ECBS replaces best-first search with focal search to guarantee a user-specified suboptimality bound [@barer2014ecbs; @pearl1982focal]. These solvers underpin many warehouse systems but become expensive under lifelong replanning.

**Prioritized and windowed planning.** Classical prioritized planning assigns agent order and plans sequentially against reservations [@silver2005whca; @cap2015prioritized]. WHCA* commits only inside a window [@silver2005whca]. RHCR decomposes lifelong MAPF into windowed instances and replans every $h$ steps [@li2021rhcr]. Experience-warmed variants accelerate successive queries [@madar2022exrhcr]. Our meetings also use a window, but negotiate *stage* and *concurrency* explicitly and execute with cheap follow between meetings.

**Reactive lifelong solvers.** PIBT uses priority inheritance and backtracking for iterative MAPF/MAPD [@okumura2022pibt]. Learning-augmented lifelong methods combine planning and RL policies [@skrynnik2024follow; @damani2021primal]. We keep learning small and gated for auditability.

**Fleet sizing and congestion.** Competition analyses highlight concurrency, congestion, and myopia as open challenges [@chen2024scaling]. FACN addresses operational $K$ rather than purchasing agents: for a fixed fleet, which subset may claim work.

**MAPD formulations.** Lifelong pickup-and-delivery couples assignment and routing [@ma2017mapd2; @liu2019lifelong]. Our evaluation uses warehouse-like MAPD streams with FIFO station constraints and vertex/swap conflicts.

---

## 3. Problem Formulation

Let $G=(V,E)$ be a 4-connected grid. A fleet $A=\{a_i\}_{i=1}^{n}$ executes lifelong pickup–delivery tasks. Each agent occupies one cell per discrete time, may wait, and may rotate in place by $\pm 90^\circ$ or $180^\circ$ (each action costs one tick in our motion model). **Vertex conflicts** (two agents in the same cell at the same time) and **edge-swap conflicts** are forbidden. Pickup stations enforce FIFO and at most one pickup per station per tick. A trajectory is **VALID** iff all kinematic, capacity, and conflict constraints hold. Quality metrics: $\textit{done}$ (correct deliveries), $\textit{full100}$ (all tasks done), $\textit{sim}$ (finish time of the last delivery), and $\textit{wall}$ (planner runtime).

We study stress maps SH01–40 (official extended suite), SH01–20 (classical search contrast), and a synthetic SYN 10k suite with equal generator quotas easy / mid / hard (3333 / 3334 / 3333), each map with an official stream of approximately 100 tasks.

---

## 4. Method: Meeting-RH / RRSC Hybrid Stack

### 4.1 Dual timescales

**Slow (meeting).** A meeting triggers at $t{=}0$, when $t-t_{\mathrm{last}}\ge H{=}12$, when stall$\ge 24$ with gap$\ge 8$, or under dense/sparse no-progress rules. Inside a meeting the stack: (i) builds path caches; (ii) chooses stages via StageNet or teacher (ASA); (iii) applies region soft-admission; (iv) rewrites contested destinations and pad egress (including FG-CEBI/E4 when enabled); (v) runs priority-ordered **windowed space-time BFS** with horizon $W\in\{16,28\}$; (vi) repairs the window; (vii) dual-lexicographic legalization when $10\le n\le 14$; (viii) issues `StageContract`s with TTL${=}16$.

**Fast (inter-meeting, RRSC).** Road-rights / traffic guidance → follow commit heads or waypoints → low-priority gap yield; PGFA may clear the BFS prefix of a single focal beneficiary when stall/streak thresholds fire. Contested-dest and pad-egress also run every tick.

**Serial recovery.** On dense / high-pack maps, when parallel progress stalls, a lead agent is drained with legal one-step desires only (through `_apply_desired` / online validation)—no teleport and no multi-cell snaps. This is an emergency channel, not a CBS substitute.

This differs from RHCR [@li2021rhcr]: we do not invoke a full joint windowed MAPF solver every replan period for all conflicts; we negotiate a compact set of slow variables and rely on protocols, local repair, and serial recovery when needed.

### 4.2 Geometry gates for capacity and learning

**Multi-Band TBC** sets a static baseline $K_{\mathrm{TBC}}$ from $(n,\textit{near})$ bands. **FACN** concatenates static $g\in\mathbb{R}^{10}$ and dynamic $x\in\mathbb{R}^{12}$ into $\mathbb{R}^{22}$; the default head predicts absolute $K$ classes (`facn_k_v1`), while a legacy head predicts $\Delta\in\{-2,\ldots,+4\}$ with $K=\mathrm{clip}(K_{\mathrm{TBC}}+\Delta)$. **AFA** clips raises/lowers using throat occupancy, same-destination clusters, and stall/no-progress. Claiming respects $K$; BFS edge costs are untouched. Default SH evaluation keeps RuleNet / CGPN / Transformer off.

### 4.3 StageNet

For each agent, candidates include FINAL (goal cell), APPROACH at roughly $1/3$ and $2/3$ along a geometric path, and CLEAR (a nearby low-stay cell). Agent features $x_a\in\mathbb{R}^{8}$ encode normalized position, goal, Manhattan distance, load/assign status, blocked streak, and region occupancy/heat. An MLP ($8{\to}64{\to}64$, ckpt `stage_selector_v1`) with scoring/priority heads outputs stage logits and $p$. Training uses imitation learning (stage CE + listwise priority + fleet regularization). **ASA** switches to a handcrafted teacher on regimes where the net is noisy.

### 4.4 Protocol suite (summary)

Each tool maps to a failure mode: contested-destination gates prevent same-pad head-ons; pad egress and FG-CEBI enforce egress-before-ingress; E4 sticky egress clears post-unload deg$\le 2$ occupancy; progress pulses briefly lower $K$ and widen $W$ under no-progress; PGFA prevents mutual-yield livelock by helping one focal agent; DLO reduces hash-order jitter in legalization; region admit soft-caps FINAL density per tile. The umbrella name **PGCP** denotes the corridor-oriented subset.

![Figure 1. Method overview](../figures/fig1_overview.jpg)

*Figure 1. Meeting-RH / RRSC stack: geometry gates, meetings, tick execution, and FACN feedback on $K$.*

![Figure 2. Meeting lifecycle](../figures/fig2_meeting.jpg)

*Figure 2. Meeting lifecycle: pre-follow → trigger → inputs → internal steps → contracts → return.*

---

## 5. Experiments

### 5.1 Setup

**Primary suites:** (i) SH01–40 with official ~100-task streams; (ii) SYN 10k stratified by generator regime. Current stack `policy=rrsc`, `use_facn=True`, checkpoints `facn_k_v1.pt` + `stage_selector_v1.pt`. Reproduction: `PYTHONHASHSEED=0`, `GREED_SKIP_TRAJ=1`, CPU, per-map subprocess isolation. Primary comparisons require VALID trajectories.

**Classical contrasts:** (i) SH01–20 prior benchmark rows for PIBT/M0/PP/ECBS/Hier (not re-executed this round); Ours is the SH01–20 slice of the SH01–40 retest. (ii) Seed-0 stratified SYN sample, $n{=}30$ maps/tier, wall${=}900$s, sim cap 80k—full 10k re-runs of ECBS/Hier remain prohibitive.

### 5.2 Main results

**Table 1.** Aggregate results on SH01–20 (official 100). Lower sim/wall is better among VALID$\land$full100 methods. † sim on incomplete maps is not comparable as “faster.” ‡ SH17 under the current stack is sim 11739 / wall 80.1s (serial recovery); excluding SH17, Ours averages ≈1913 / 12.0s.

| Method | full100 | VALID | avg_done | avg_sim | avg_wall |
|--------|---------|-------|----------|---------|----------|
| PIBT | 8/20 | 20/20 | 63.9 | 62811 | 40.5s |
| M0 | 4/20 | 20/20 | 44.6 | 942† | 1478s |
| PP | 1/20 | 7/20 | 32.4 | 848† | 1716s |
| ECBS | 20/20 | 20/20 | 100 | 7364 | 543s |
| Hier | 20/20 | 20/20 | 100 | 4018 | 1032s |
| **Ours (current)‡** | **20/20** | **20/20** | **100** | **2404** | **15.4s** |

**Table 2.** SH01–40 current stack vs historical noFACN (both reproducible from repository summaries).

| Setting | full100 | VALID | avg_sim | avg_wall |
|---------|---------|-------|---------|----------|
| noFACN (historical) | 40/40 | 40/40 | 1517 | 19.3s |
| **Ours RRSC+FACN-K** | **40/40** | **40/40** | **1786** | **13.0s** |

**Table 3.** SYN 10k by generator regime (RRSC+FACN-K). avg\_sim / avg\_wall over full100$\land$VALID only.

| Regime | maps | full100 | VALID | avg_done | avg_sim | avg_wall |
|--------|------|---------|-------|----------|---------|----------|
| easy | 3333 | 3333/3333 | 3333/3333 | 100.0 | 847.5 | 12.2s |
| medium | 3334 | 3334/3334 | 3334/3334 | 100.0 | 1701.0 | 11.7s |
| hard | 3333 | 3317/3333 | 3331/3333 | 99.8 | 2991.1 | 19.2s |
| ALL | 10000 | 9984/10000 | 9998/10000 | 99.9 | 1844.7 | 14.4s |

**Table 4.** Stratified classical sample on SYN ($n{=}30$/tier, seed${=}0$, wall${=}900$s): full100 counts. Matched RRSC fold from the full-10k log is 30/30 in every tier (easy/mid/hard avg\_sim 883 / 1576 / 3211).

| Method | easy | medium | hard | ALL |
|--------|------|--------|------|-----|
| PIBT | 1/30 | 0/30 | 0/30 | 1/90 |
| M0 | 2/30 | 2/30 | 0/30 | 4/90 |
| PP | 0/30 | 0/30 | 0/30 | 0/90 |
| ECBS | 17/30 | 9/30 | 1/30 | 27/90 |
| Hier | 8/30 | 10/30 | 3/30 | 21/90 |
| **Ours (same sample)** | **30/30** | **30/30** | **30/30** | **90/90** |

**Discussion.** (i) Versus ECBS/Hier, the current stack keeps 20/20 VALID full completion on SH01–20 with ~15s wall vs 543–1032s; sim remains well below ECBS/Hier, but is higher than an earlier freeze (~1708/~28s) because of SH17 serial recovery—we disclose rather than hide this. (ii) On SH01–40, the robust gain versus noFACN is **wall-clock** (about −6.3s/map; 34/40 maps faster), while sim is mixed (20 better / 20 worse; mean gap dominated by SH17). We no longer claim an unreproducible “FACN −5.8% avg\_sim.” (iii) On SYN 10k, completion stays perfect through medium and high on hard; makespan tracks regime difficulty. (iv) On the stratified sample, windowed ECBS/Hier degrade sharply with hardness while RRSC stays 30/30; PIBT/M0/PP rarely finish—low sim with near-900s wall is usually a timeout, not a success.

### 5.3 Ablations

**Table 5.** Same-machine FACN-K / serial leave-one-out (`facn_k_v1`, RRSC). SYN30 = seed-0 stratified $n{=}30$/tier. SH40 avg_sim over full100 only (SH17 incomplete in this harness—see note).

| variant | SH40 full100 | SH excl-17 avg sim | SYN30 easy sim | SYN30 ALL full100 / sim |
|---------|--------------|--------------------|----------------|-------------------------|
| full | 39/40 | 1531 | 883 | 90/90 / 1886 |
| no_facn | 39/40 | 1610 | 1140 | 90/90 / 1971 |
| no_serial | 39/40 | 1570 | 859 | 90/90 / 1876 |
| no_facn_no_serial | 38/40 | 1659 | 1119 | 90/90 / 1963 |

FACN mainly improves **throughput on open / easy** maps (SYN easy −22.5% avg_sim on the $n{=}30$ sample; SH excl-17 paired mean $\Delta$sim no_facn$-$full $=+79$, 21/39 worse without FACN; SH20 741$\to$860). Serial mainly protects **completion** on pathological dense maps: SH17 with serial reaches done 98–99; without serial stalls at done 80; `no_facn_no_serial` also loses SH39. Report-2 leave-one-outs still hold: no StageNet collapses SH10/17 (done 60/32); no PGCP drops SH10/11/12/17; no PGFA can destroy SH17 (done 20). Global direction-field nets / RuleNet stay off in the default stack.

**Table 5b.** Full SYN 10k downgrade (`GREED_DOWNGRADE=facn`; `facn_serial_ablation_syn10k.jsonl`). avg\_sim over full100 only.

| variant | easy sim | mid sim | hard sim | full100 | ALL avg\_sim | ALL avg\_wall |
|---------|----------|---------|----------|---------|--------------|---------------|
| full | 847.5 | 1700.2 | 3049.3 | 9989/10000 | 1864.5 | 11.5s |
| no\_facn | 1053.0 | 1700.2 | 3041.6 | 9988/10000 | 1930.4 | 10.5s |

On the full 10k, FACN cuts easy avg\_sim $1053\to848$ (−19.5%) and overall avg\_sim $1930\to1865$ (−3.4%). Mid is unchanged; hard sim is essentially flat. Completion is the same (9989 vs 9988). Wall is not improved by FACN on this run (11.5s vs 10.5s).

![Figure 3. StageNet](../figures/fig3_stagenet.jpg)

*Figure 3. StageNet I/O (8-D agent state; ASA is an external gate).*

![Figure 4. FACN](../figures/fig4_facn.jpg)

*Figure 4. FACN I/O: static $g$ and dynamic $x$ → $K$ (default absolute-$K$ head; AFA clip).*

### 5.4 Why windowed BFS beats serial M0 A*

Although both touch search, M0 repeatedly runs **full-horizon space-time A*** against a dense reservation table at assignment time. Meeting-RH mostly executes contract following; meetings call **priority-ordered space-time BFS** only inside $W$. Thus call frequency, search depth, and conflict thrash all drop—explaining wall-clock gaps even when “search” remains in the stack.

---

## 6. Limitations and Threats to Validity

The stack is incomplete relative to CBS and may fail on pathological maps. Serial recovery can inflate sim/wall on a few maps (e.g., SH17). FACN held-out generalization across map families remains limited. Protocols require maintenance and can interact. Stress maps are not a full industrial digital twin. Results use fixed seeds and CPU; GPU training is offline only. Table 1 reuses prior SH01–20 benchmark numbers for classical rows; Table 4 is a 90-map stratified sample rather than a full 10k re-run of ECBS/Hier. Residual SYN failures concentrate in the hard regime (16 non-OK maps).

---

## 7. Conclusion

We presented Meeting-RH / RRSC, an explainable hybrid for lifelong MAPD that couples geometry-gated protocols with two small networks—StageNet for stage/priority and FACN for operational concurrency $K$—plus legal serial recovery on dense maps. Empirically, the stack reaches 40/40 VALID on SH01–40, 9984/10000 full100 on SYN 10k, and 90/90 on a stratified classical sample where ECBS/Hier collapse on hard maps, with wall-clock well below noFACN and strong search baselines. Future work includes reducing SH17-class serial cost, stronger held-out concurrency learning, tighter integration with anytime windowed search [@li2021mapflns], and richer kinodynamic models [@chen2024scaling].

---

## References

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

## Appendix A. FACN Feature Tables

**Static $g\in\mathbb{R}^{10}$:** $n$, free cells, near_pad_deg2, #pickups, #dropoffs, density, idle-pool ratio, $K_{\mathrm{TBC}}$, region-free mean/max (normalized as in code).

**Dynamic $x\in\mathbb{R}^{12}$:** busy, idle, remaining, done_rate, stall, avg commit $H$, repairs, conflict heat, region occupancy, #dest-gates, same-dest cluster, throat occupancy.

## Appendix B. Reproducibility

Entry point: `python -m greed_coop_mcts` with `policy=rrsc`, `use_facn=True`; checkpoints `facn_k_v1.pt` and `stage_selector_v1.pt`. SH01–40 summary: `greed_coop_mcts/results/sh01_40_post_refactor_summary.json`; method compare: `SH01_40_METHOD_COMPARE.md`. Meeting constants: `MEET_H=12`, `MEET_W\in\{16,28\}`.
