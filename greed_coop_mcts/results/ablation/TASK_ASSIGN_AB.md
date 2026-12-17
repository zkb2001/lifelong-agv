# Task Assign A/B (PGTM-lite)

Global min-cost bipartite claim matching vs station-ordered greedy nearest AGV.

- Cost: `spath(agv→door) + 0.35·spath(door→dest) + 12·dest_load`
- Flag: `use_ai_assign=True` (default ON after KEEP); override `GREED_AI_ASSIGN=0/1`
- Suite: SYN mid+hard, 15/tier, seed=0 (30 paired maps)

| regime | n | avg sim base | avg sim AI | Δsim | % | AI wins | wall base→AI |
|--------|---|--------------|------------|------|---|---------|--------------|
| mid | 15 | 1582.9 | 1491.1 | 91.8 | 5.8% | 11/15 | 16.0→11.7 |
| hard | 15 | 2985.7 | 2558.6 | 427.1 | 14.3% | 12/15 | 18.8→15.7 |
| ALL | 30 | 2284.3 | 2024.8 | 259.5 | **11.4%** | 23/30 | 17.4→13.7 |

Completion: base fail 0, AI fail 0 (all 30 full100∧VALID).

**Decision: KEEP** (rule: `%Δsim ≥ 5` and no completion regression).

Artifacts: `task_assign_ab.jsonl`, `task_assign_ab_summary.json`, `_bench_task_assign.py`.
