"""Stratified easy/mid/hard report for a bench JSON vs syn10k baseline."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

BASE = (
    Path(__file__).resolve().parents[3]
    / "final_version"
    / "greed_coop_mcts"
    / "results"
    / "ablation"
    / "syn10k_urgent.jsonl"
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=str, required=True)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    bench = json.loads(Path(args.bench).read_text(encoding="utf-8"))
    rows = bench.get("rows") or []
    base = {}
    want = {int(r["idx"]) for r in rows}
    with BASE.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            i = int(rec.get("idx") or -1)
            if i in want:
                base[i] = rec
    by = defaultdict(list)
    for r in rows:
        if not r.get("ok"):
            continue
        i = int(r["idx"])
        reg = (base.get(i) or {}).get("regime", "?")
        by[reg].append(r)
        by["ALL"].append(r)

    def mean(xs):
        return sum(xs) / len(xs) if xs else None

    out = {}
    for reg, rs in by.items():
        to = [float(x["urgent_timeout_rate"]) for x in rs]
        ot = [float(x["urgent_avg_overtime"]) for x in rs]
        to_b, ot_b, sim_a, sim_b = [], [], [], []
        d10 = d20 = 0
        for x in rs:
            b = base[int(x["idx"])]
            bt = float(b.get("urgent_timeout_rate") or 0)
            at = float(x["urgent_timeout_rate"])
            to_b.append(bt)
            ot_b.append(float(b.get("urgent_avg_overtime") or 0))
            if x.get("full100") and b.get("full100") and x.get("sim") and b.get("sim"):
                sim_a.append(float(x["sim"]))
                sim_b.append(float(b["sim"]))
                to_rel = (bt - at) / bt if bt > 1e-9 else (0.0 if at <= 1e-9 else -1.0)
                sim_ok = float(x["sim"]) <= float(b["sim"]) * 1.0000001
                if to_rel >= 0.10 and sim_ok:
                    d10 += 1
                if to_rel >= 0.20 and sim_ok:
                    d20 += 1
        mt, mb = mean(to), mean(to_b)
        ms, msb = mean(sim_a), mean(sim_b)
        out[reg] = {
            "n": len(rs),
            "to": mt,
            "to_base": mb,
            "to_rel": (mb - mt) / mb if mb and mb > 1e-9 else None,
            "ot": mean(ot),
            "ot_base": mean(ot_b),
            "sim": ms,
            "sim_base": msb,
            "sim_rel": (msb - ms) / msb if ms and msb and msb > 1e-9 else None,
            "full100": mean([1.0 if x.get("full100") else 0.0 for x in rs]),
            "dual10_frac": d10 / max(1, len(sim_a)),
            "dual20_frac": d20 / max(1, len(sim_a)),
        }
    text = json.dumps(out, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
