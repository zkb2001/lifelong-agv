"""Dump heuristic serial ON labels for SerialNet BC (GREED_SERIAL_RECORD=1)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

from greed_coop_mcts.paths import RESULTS

OUT = RESULTS / "serial_teacher"
HOLDOUT = RESULTS / "ablation" / "hard_holdout100_idxs.json"
HARD5 = [13541, 14613, 18665, 19426, 19431]


def _one(idx: int, wall: float, sim: int) -> dict:
    os.environ["PYTHONHASHSEED"] = str(int(idx))
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_URGENT_PROMOTE"] = "1"
    os.environ["GREED_SERIAL_RECORD"] = "1"
    os.environ["GREED_ASSIGN_PURE"] = "1"
    os.environ["GREED_ASSIGN_RANK"] = "0"
    os.environ.setdefault("GREED_PURE_MEET", "0")
    # Record heuristic serial — do NOT enable PURE_CTRL (would alter labels).
    os.environ.pop("GREED_PURE_CTRL", None)
    from greed_coop_mcts.solve import solve
    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    meta = load_synth_meta(int(idx))
    r = solve(
        int(idx),
        meta=meta,
        policy="rrsc",
        device="cpu",
        wall_timeout=float(wall),
        max_sim_time=int(sim),
        use_facn=True,
        use_serial=True,
        result_tag="serial_dump",
    )
    n = 0
    for rec in OUT.glob(f"*_{idx}_serial_rec.json"):
        try:
            n = len(json.loads(rec.read_text(encoding="utf-8")).get("steps") or [])
        except Exception:  # noqa: BLE001
            n = 0
        break
    if n == 0:
        for rec in OUT.glob("*_serial_rec.json"):
            try:
                blob = json.loads(rec.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            if int(blob.get("slot") or -1) == int(idx):
                n = len(blob.get("steps") or [])
                break
    return {
        "idx": int(idx),
        "done": int(r.get("tasks_completed") or 0),
        "total": int(r.get("tasks_total") or 0),
        "n_serial_steps": n,
        "to": float(r.get("urgent_timeout_rate") or 0),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", type=str, default="hard5", choices=["hard5", "holdout20", "holdout"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--wall", type=float, default=180.0)
    ap.add_argument("--sim", type=int, default=80000)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.set == "hard5":
        idxs = list(HARD5)
    else:
        blob = json.loads(HOLDOUT.read_text(encoding="utf-8"))
        idxs = [int(i) for i in blob["idxs"]]
        if args.set == "holdout20":
            idxs = idxs[:20]
    if int(args.limit) > 0:
        idxs = idxs[: int(args.limit)]
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"[serial-dump] n={len(idxs)} workers={args.workers}", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = {ex.submit(_one, i, args.wall, args.sim): i for i in idxs}
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            print(
                f"  SYN_{r['idx']}: steps={r['n_serial_steps']} "
                f"done={r['done']}/{r['total']} to={r['to']:.3f}",
                flush=True,
            )
    (OUT / f"dump_{args.set}_meta.json").write_text(
        json.dumps({"rows": rows}, indent=2), encoding="utf-8"
    )
    print(f"[serial-dump] done maps={len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
