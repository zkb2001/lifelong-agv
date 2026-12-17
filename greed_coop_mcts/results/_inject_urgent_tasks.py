"""Inject ~12% Urgent tasks into SYN + SH task CSVs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from greed_coop_mcts.paths import MAP_EXPORTS, MAP_EXPORTS_SYNTH, RESULTS
from greed_coop_mcts.urgent_tasks import inject_urgent_csv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--syn", action="store_true", default=True)
    ap.add_argument("--no-syn", action="store_true")
    ap.add_argument("--sh", action="store_true", default=True)
    ap.add_argument("--no-sh", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="0=all")
    args = ap.parse_args()

    paths: list[Path] = []
    if args.syn and not args.no_syn:
        paths.extend(sorted(MAP_EXPORTS_SYNTH.glob("SYN_*_task.csv")))
    if args.sh and not args.no_sh:
        paths.extend(sorted(MAP_EXPORTS.glob("SH_custom_*_task.csv")))
    if args.limit > 0:
        paths = paths[: int(args.limit)]

    rows = []
    for i, p in enumerate(paths):
        r = inject_urgent_csv(p, frac=float(args.frac), seed=int(args.seed))
        rows.append(r)
        if (i + 1) % 500 == 0 or i == 0 or i + 1 == len(paths):
            print(
                f"[inject] {i+1}/{len(paths)} {Path(r['path']).name} "
                f"urgent={r['n_urgent']}/{r['n']}",
                flush=True,
            )
    summary = {
        "n_files": len(rows),
        "frac": args.frac,
        "seed": args.seed,
        "total_urgent": sum(int(r["n_urgent"]) for r in rows),
        "total_tasks": sum(int(r["n"]) for r in rows),
    }
    out = RESULTS / "urgent_inject_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
