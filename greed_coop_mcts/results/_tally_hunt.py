import json
from collections import Counter
from pathlib import Path

for name, p in [
    ("SH", Path("greed_coop_mcts/results/sh01_40_q6.jsonl")),
    ("SYN", Path("greed_coop_mcts/results/vi_hunt_stop10_v14.jsonl")),
]:
    if not p.exists():
        print(name, "missing")
        continue
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    c = Counter(r["label"] for r in rows)
    print(name, "n=", len(rows), dict(c))
    bad = [r for r in rows if r["label"] != "OK"]
    for r in bad[:80]:
        print(
            " ",
            r["id"],
            r["label"],
            f"done={r['done']}/{r['total']}",
            f"sim={r.get('sim')}",
            f"wall={r.get('wall')}",
            r.get("validate_summary"),
            f"mot={r.get('mot')} coll={r.get('coll')} swap={r.get('swap')} hw={r.get('hard_wall')}",
        )
    if len(bad) > 80:
        print(" ...", len(bad) - 80, "more")
