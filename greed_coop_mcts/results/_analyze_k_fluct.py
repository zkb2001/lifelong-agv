"""Analyze why fluctuating Meeting-K search underperformed fixed K=5."""
from __future__ import annotations

import json
from pathlib import Path

BASE = Path(__file__).resolve().parent / "ablation"


def load(name: str) -> dict:
    j = json.loads((BASE / f"ai_pure_ctrl_hard5_{name}.json").read_text(encoding="utf-8"))
    return {int(r["idx"]): r for r in j["rows"]}, j


def main() -> None:
    sticky, _ = load("k_sticky2")
    free, jfree = load("k_sim_oracle4")
    band, _ = load("k_sim_band46")
    fix, jfix = load("k_fixed5")
    idxs = sorted(fix.keys())

    print("=== per-map TO / sim / steal ===")
    hdr = (
        f"{'idx':>8} {'stickyTO':>8} {'freeTO':>7} {'bandTO':>7} {'fix5TO':>7} "
        f"{'stickySim':>9} {'freeSim':>8} {'bandSim':>8} {'fix5Sim':>8} "
        f"{'stealF':>6} {'steal5':>6}"
    )
    print(hdr)
    for i in idxs:
        s, f, b, x = sticky[i], free[i], band[i], fix[i]
        print(
            f"{i:8d} {s['urgent_timeout_rate']:8.3f} {f['urgent_timeout_rate']:7.3f} "
            f"{b['urgent_timeout_rate']:7.3f} {x['urgent_timeout_rate']:7.3f} "
            f"{s['sim']:9.0f} {f['sim']:8.0f} {b['sim']:8.0f} {x['sim']:8.0f} "
            f"{f.get('n_urgent_steal', 0):6d} {x.get('n_urgent_steal', 0):6d}"
        )

    print("\n=== free vs fix5 deltas ( + = free worse on TO / slower ) ===")
    for i in idxs:
        f, x = free[i], fix[i]
        print(
            f"  {i}: dTO={f['urgent_timeout_rate'] - x['urgent_timeout_rate']:+.3f} "
            f"dSim={f['sim'] - x['sim']:+.0f} "
            f"dSteal={f.get('n_urgent_steal', 0) - x.get('n_urgent_steal', 0):+d} "
            f"dOT={float(f.get('urgent_avg_overtime') or 0) - float(x.get('urgent_avg_overtime') or 0):+.1f}"
        )

    print("\n=== aggregate ===")
    for name, j in [
        ("sticky", json.loads((BASE / "ai_pure_ctrl_hard5_k_sticky2.json").read_text(encoding="utf-8"))),
        ("free", jfree),
        ("band46", json.loads((BASE / "ai_pure_ctrl_hard5_k_sim_band46.json").read_text(encoding="utf-8"))),
        ("fix5", jfix),
    ]:
        print(
            f"  {name}: to={j['timeout_mean']:.4f} to_rel={j['timeout_rel_drop']:+.3f} "
            f"sim={j['avg_sim_full']:.1f} sim_rel={j['sim_rel_drop']:+.3f} "
            f"ot_rel={j['overtime_rel_drop']:+.3f} dual20={j['hit_dual_20pct']}"
        )

    # How often free is worse than fix5 on the dual-critical metric (TO)
    worse_to = sum(
        1 for i in idxs if free[i]["urgent_timeout_rate"] > fix[i]["urgent_timeout_rate"] + 1e-9
    )
    better_to = sum(
        1 for i in idxs if free[i]["urgent_timeout_rate"] + 1e-9 < fix[i]["urgent_timeout_rate"]
    )
    worse_sim = sum(1 for i in idxs if free[i]["sim"] > fix[i]["sim"])
    print(f"\nfree worse TO than fix5 on {worse_to}/{len(idxs)} maps; better on {better_to}")
    print(f"free slower sim than fix5 on {worse_sim}/{len(idxs)} maps")


if __name__ == "__main__":
    main()
