"""Retest SH01-40 with current solve; write JSONL + summary for comparison."""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "greed_coop_mcts" / "results"
CKPT = ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1.pt"
JSONL = OUT / "sh01_40_post_refactor.jsonl"
SUMMARY = OUT / "sh01_40_post_refactor_summary.json"
WALL = float(os.environ.get("GREED_SH_WALL", "600"))
WORKERS = int(os.environ.get("GREED_SH_WORKERS", "4") or 4)


def run_slot(slot: int) -> dict:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    if CKPT.is_file():
        os.environ["GREED_FACN_CKPT"] = str(CKPT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from greed_coop_mcts.solve import solve

    t0 = time.perf_counter()
    try:
        r = solve(
            int(slot),
            policy="rrsc",
            use_facn=True,
            wall_timeout=float(WALL),
            max_sim_time=80000,
            device="cpu",
        )
        err = None
    except Exception as exc:  # noqa: BLE001
        r = {"slot": slot}
        err = f"{type(exc).__name__}: {exc}"
    wall = round(time.perf_counter() - t0, 2)
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    ok = bool(r.get("validate_ok")) and done == total and err is None
    return {
        "slot": int(slot),
        "id": f"SH{int(slot):02d}",
        "done": done,
        "total": total,
        "sim": r.get("sim_time"),
        "wall": wall,
        "report_wall": r.get("wall_seconds"),
        "valid": bool(r.get("validate_ok")) if r else False,
        "ok": ok,
        "planner": r.get("planner"),
        "policy": r.get("policy"),
        "base_fleet_busy": r.get("base_fleet_busy"),
        "facn_delta": r.get("facn_delta"),
        "err": err,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    slots = list(range(1, 41))
    # Fresh file
    if JSONL.exists():
        JSONL.unlink()
    rows: list[dict] = []
    t_all = time.perf_counter()
    print(
        f"[sh01-40] slots=1-40 workers={WORKERS} wall={WALL} "
        f"skip_traj=1 -> {JSONL.name}",
        flush=True,
    )
    with JSONL.open("a", encoding="utf-8") as out, ProcessPoolExecutor(
        max_workers=max(1, WORKERS)
    ) as ex:
        futs = {ex.submit(run_slot, s): s for s in slots}
        for fut in as_completed(futs):
            row = fut.result()
            rows.append(row)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(
                f"[{len(rows)}/40] {row['id']} "
                f"done={row['done']}/{row['total']} "
                f"sim={row['sim']} wall={row['wall']} "
                f"ok={int(row['ok'])} valid={int(row['valid'])}",
                flush=True,
            )
    rows.sort(key=lambda r: int(r["slot"]))
    n_ok = sum(1 for r in rows if r.get("ok"))
    sims = [int(r["sim"]) for r in rows if r.get("ok") and r.get("sim") is not None]
    walls = [float(r["wall"]) for r in rows if r.get("ok")]
    summary = {
        "n": len(rows),
        "ok": n_ok,
        "fail": [r["id"] for r in rows if not r.get("ok")],
        "avg_sim": round(sum(sims) / len(sims), 1) if sims else None,
        "avg_wall": round(sum(walls) / len(walls), 2) if walls else None,
        "sum_wall": round(sum(walls), 2) if walls else None,
        "elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
        "jsonl": str(JSONL),
        "rows": rows,
    }
    SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SUMMARY", json.dumps({k: summary[k] for k in summary if k != "rows"}), flush=True)
    return 0 if n_ok == 40 else 1


if __name__ == "__main__":
    raise SystemExit(main())
