import json
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load(p: Path):
    rows = []
    for line in Path(p).open(encoding="utf-8"):
        if line.strip():
            rows.append(json.loads(line))
    return rows


cur = ROOT / "greed_coop_mcts" / "results" / "bench_10k_hard.jsonl"
pre = ROOT / "greed_coop_mcts" / "results" / "bench_10k_hard_pre_endgamefix.jsonl"
sh = ROOT / "greed_coop_mcts" / "results" / "SH01_40_post_endgamefix.jsonl"

rows = load(cur)
vi = [r for r in rows if r["label"] == "VALID_INCOMPLETE"]
ok = [r for r in rows if r["label"] == "OK"]
print("CUR finished", len(rows), "VI", len(vi), "OK", len(ok))
print("=== ALL CURRENT VI ===")
for r in sorted(vi, key=lambda x: (int(x["done"]), x["id"])):
    print(
        f"{r['id']} done={r['done']}/{r['total']} sim={r['sim']} "
        f"wall={r['wall']} valid={r['valid']} mot={r['mot']} coll={r['coll']}"
    )

sims = [int(r["sim"]) for r in ok if r.get("sim") is not None]
print(
    "OK sim: n",
    len(sims),
    "min",
    min(sims),
    "p10",
    sorted(sims)[len(sims) // 10],
    "median",
    statistics.median(sims),
    "mean",
    round(statistics.mean(sims), 1),
    "p90",
    sorted(sims)[9 * len(sims) // 10],
    "max",
    max(sims),
)
b = Counter()
for r in vi:
    d = int(r["done"])
    b["0-19" if d < 20 else "20-49" if d < 50 else "50-79" if d < 80 else "80-99"] += 1
print("VI done buckets", dict(b))

if pre.exists():
    pr = load(pre)
    pvi = {r["id"]: r for r in pr if r["label"] == "VALID_INCOMPLETE"}
    pok = {r["id"]: r for r in pr if r["label"] == "OK"}
    print("PRE VI", len(pvi), "OK", len(pok), "finished", len(pr))
    print("--- current VI vs pre ---")
    for r in sorted(vi, key=lambda x: x["id"]):
        pid = r["id"]
        if pid in pvi:
            o = pvi[pid]
            print(
                f"{pid} CUR done={r['done']} sim={r['sim']} | "
                f"PRE VI done={o['done']} sim={o['sim']}"
            )
        elif pid in pok:
            o = pok[pid]
            print(
                f"{pid} CUR VI done={r['done']} sim={r['sim']} | "
                f"PRE was OK done={o['done']} sim={o['sim']}  <<REGRESSION?"
            )
        else:
            print(f"{pid} CUR VI done={r['done']} | PRE missing")
    cur_ids = {r["id"] for r in vi}
    cur_ok = {r["id"]: r for r in ok}
    fixed = [
        r
        for r in pr
        if r["label"] == "VALID_INCOMPLETE" and r["id"] not in cur_ids
    ]
    became_ok = [r for r in fixed if r["id"] in cur_ok]
    print("PRE VI not in CUR VI:", len(fixed), "became OK:", len(became_ok))
    late_pre = [r for r in pvi.values() if int(r["done"]) >= 80]
    print("PRE late VI (done>=80):", len(late_pre))
    for r in sorted(late_pre, key=lambda x: x["id"])[:40]:
        cid = cur_ok.get(r["id"])
        still = next((x for x in vi if x["id"] == r["id"]), None)
        tag = (
            f"CUR OK sim={cid['sim']}"
            if cid
            else (f"CUR VI done={still['done']}" if still else "CUR missing")
        )
        print(f"  latePRE {r['id']} done={r['done']} -> {tag}")

if sh.exists():
    sr = load(sh)
    labs = Counter(r.get("label") for r in sr)
    print("SH rows", len(sr), dict(labs))
    oksh = [r for r in sr if r.get("label") == "OK"]
    if oksh:
        ss = [int(r["sim"]) for r in oksh]
        print(
            "SH OK sim mean",
            round(statistics.mean(ss), 1),
            "min",
            min(ss),
            "max",
            max(ss),
            "n",
            len(ss),
        )
        print("SH sample keys", sorted(oksh[0].keys()))
