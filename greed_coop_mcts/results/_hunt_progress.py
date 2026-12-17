import json
import sys
from collections import Counter
from pathlib import Path

p = Path(sys.argv[1] if len(sys.argv) > 1 else "vi_hunt_stop10_v4.jsonl")
if not p.is_file():
    print("missing", p)
    raise SystemExit(1)
rows = [json.loads(l) for l in p.open(encoding="utf-8")]
c = Counter(r["label"] for r in rows)
print("n", len(rows), dict(c))
pri = {15543, 16620, 19951}
print("priority:")
for r in rows:
    if int(r["id"].split("_")[1]) in pri:
        print(r)
print(
    "vi:",
    [
        (r["id"], r["done"], r["total"], r.get("sim"), r.get("wall"))
        for r in rows
        if r["label"] == "VALID_INCOMPLETE"
    ],
)
