import json
from pathlib import Path

s = json.loads(
    Path("greed_coop_mcts/results/ablation/urgent_sla_ab_hard.json").read_text(
        encoding="utf-8"
    )
)
base = {}
with open(
    "greed_coop_mcts/results/ablation/syn10k_urgent.jsonl", encoding="utf-8"
) as f:
    for line in f:
        r = json.loads(line)
        base[int(r["idx"])] = r
print(
    "mean",
    s["timeout_rate_mean_old"],
    "->",
    s["timeout_rate_mean_new"],
    "steals",
    s["sum_steal"],
)
for r in s["rows"]:
    i = r["idx"]
    b = base.get(i, {})
    dn = float(r["urgent_timeout_rate"])
    do = float(b.get("urgent_timeout_rate") or 0)
    d = dn - do
    mark = "IMPR" if d < -1e-6 else ("WORSE" if d > 1e-6 else "same")
    print(
        f"SYN_{i}: {do:.3f}->{dn:.3f} ({mark}) steal={r['n_urgent_steal']} "
        f"ot {b.get('urgent_avg_overtime')}->{r['urgent_avg_overtime']}"
    )
