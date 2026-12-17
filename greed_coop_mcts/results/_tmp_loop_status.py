import json
from pathlib import Path

p = Path("greed_coop_mcts/results/ablation/assign_rl_loop.json")
h = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else []
vals = [x for x in h if x.get("phase") == "val"]
print(f"loop_entries={len(h)} val_rounds={len(vals)}")
for v in vals[-5:]:
    print(
        f"round={v['round']} rel={v.get('rel')} hit={v.get('hit')} "
        f"rule_to={((v.get('rule') or {}).get('urgent_timeout_rate'))} "
        f"rl_to={((v.get('assign_rl') or {}).get('urgent_timeout_rate'))}"
    )
