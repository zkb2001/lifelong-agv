"""Joint PureCtrl teacher: record Serial + assign steps on dual-filtered wins.

Phase 4 ladder helper. Runs pure_ctrl episodes; keeps maps where timeout
improves vs rule baseline and sim is not worse (dual-10 filter when base known).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from greed_coop_mcts.paths import RESULTS

OUT = RESULTS / "pure_ctrl_teacher"
HOLDOUT = RESULTS / "ablation" / "hard_holdout100_idxs.json"
BASE_JSONL = (
    Path(__file__).resolve().parents[2]
    / "final_version"
    / "greed_coop_mcts"
    / "results"
    / "ablation"
    / "syn10k_urgent.jsonl"
)
# sibling final_version tree
if not BASE_JSONL.is_file():
    BASE_JSONL = (
        ROOT.parent.parent
        / "final_version"
        / "greed_coop_mcts"
        / "results"
        / "ablation"
        / "syn10k_urgent.jsonl"
    )


def _load_base(idxs: list[int]) -> dict[int, dict]:
    want = set(idxs)
    out: dict[int, dict] = {}
    if not BASE_JSONL.is_file():
        return out
    with BASE_JSONL.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            i = int(rec.get("idx") or -1)
            if i in want:
                out[i] = rec
    return out


def _one(idx: int, wall: float, sim: int, fleet: str, serial: str) -> dict:
    os.environ["PYTHONHASHSEED"] = str(int(idx))
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_URGENT_PROMOTE"] = "1"
    os.environ["GREED_ASSIGN_PURE"] = "1"
    os.environ["GREED_PURE_CTRL"] = "1"
    os.environ["GREED_ASSIGN_RANK"] = "0"
    os.environ.setdefault("GREED_PURE_MEET", "0")
    os.environ["GREED_SERIAL_RECORD"] = "1"
    if fleet:
        os.environ["GREED_ASSIGN_CKPT"] = fleet
    if serial:
        os.environ["GREED_SERIAL_CKPT"] = serial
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
        result_tag="pure_ctrl_teacher",
    )
    return {
        "idx": int(idx),
        "done": int(r.get("tasks_completed") or 0),
        "total": int(r.get("tasks_total") or 0),
        "full100": bool(int(r.get("tasks_completed") or 0) >= int(r.get("tasks_total") or 1)),
        "sim": r.get("sim_time"),
        "to": float(r.get("urgent_timeout_rate") or 0),
        "ot": float(r.get("urgent_avg_overtime") or 0),
        "n_serial_ai_allow": int(r.get("n_serial_ai_allow") or 0),
        "n_serial_ai_veto": int(r.get("n_serial_ai_veto") or 0),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--wall", type=float, default=180.0)
    ap.add_argument("--sim", type=int, default=80000)
    ap.add_argument("--fleet-ckpt", type=str, default="")
    ap.add_argument("--serial-ckpt", type=str, default="")
    ap.add_argument("--dual-min", type=float, default=0.10)
    args = ap.parse_args()

    idxs = [int(i) for i in json.loads(HOLDOUT.read_text(encoding="utf-8"))["idxs"]]
    if int(args.limit) > 0:
        idxs = idxs[: int(args.limit)]
    base = _load_base(idxs)
    OUT.mkdir(parents=True, exist_ok=True)
    fleet = args.fleet_ckpt
    serial = args.serial_ckpt
    print(f"[pure-teacher] n={len(idxs)} dual_min={args.dual_min}", flush=True)
    rows = []
    kept = []
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = {
            ex.submit(_one, i, args.wall, args.sim, fleet, serial): i for i in idxs
        }
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            b = base.get(int(r["idx"]), {})
            bt = float(b.get("urgent_timeout_rate") or 0)
            bsim = float(b.get("sim") or 0)
            to_rel = (
                0.0
                if bt <= 1e-9 and float(r["to"]) <= 1e-9
                else ((bt - float(r["to"])) / bt if bt > 1e-9 else -1.0)
            )
            sim_ok = (
                r.get("sim") is not None
                and bsim > 0
                and float(r["sim"]) <= bsim * 1.0000001
            )
            dual = bool(
                r.get("full100")
                and b.get("full100")
                and to_rel >= float(args.dual_min)
                and sim_ok
            )
            r["to_rel"] = round(to_rel, 4)
            r["dual"] = dual
            if dual:
                kept.append(r)
            print(
                f"  SYN_{r['idx']}: to={r['to']:.3f} rel={to_rel:.3f} "
                f"dual={int(dual)} sim={r.get('sim')}",
                flush=True,
            )
    outp = OUT / "teacher_holdout_meta.json"
    outp.write_text(
        json.dumps({"rows": rows, "kept": kept, "n_kept": len(kept)}, indent=2),
        encoding="utf-8",
    )
    print(f"[pure-teacher] kept={len(kept)}/{len(rows)} -> {outp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
