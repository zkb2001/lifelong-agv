"""Broad retest: SH01-40 + prior hard fails + stratified hard SYN sample."""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1.pt"
OUT = ROOT / "greed_coop_mcts" / "results" / "broad_retest_after_station_nav.json"

PRIOR = [
    10003,
    10007,
    10030,
    10054,
    10071,
    10079,
    10124,
    10138,
    10463,
    10652,
    10912,
    11352,
    11442,
    11608,
    12411,
]


def hard_ids() -> list[int]:
    png = ROOT / "greed_coop_mcts" / "results" / "synth_hard_png"
    ids: list[int] = []
    for p in png.glob("SYN_*.png"):
        try:
            ids.append(int(p.stem.split("_")[1]))
        except Exception:
            pass
    return sorted(set(ids))


def build_jobs() -> list[tuple[str, int]]:
    h = hard_ids()
    step = max(1, len(h) // 40)
    sample = [h[i] for i in range(0, len(h), step)][:40]
    jobs: list[tuple[str, int]] = [("SH", i) for i in range(1, 41)]
    seen: set[int] = set()
    for i in PRIOR + sample:
        if i not in seen:
            seen.add(i)
            jobs.append(("SYN", i))
    return jobs


def run(item: tuple[str, int]) -> dict:
    kind, idx = item
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["GREED_SKIP_TRAJ"] = "0"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_FACN_CKPT"] = str(CKPT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from greed_coop_mcts.solve import solve

    t0 = time.perf_counter()
    if kind == "SYN":
        from greed_coop_mcts.synth_maps.generate import load_synth_meta

        meta = dict(load_synth_meta(idx))
        meta["n_tasks"] = 100
        r = solve(
            idx,
            meta=meta,
            policy="rrsc",
            use_facn=True,
            wall_timeout=300.0,
            max_sim_time=80000,
            device="cpu",
        )
        tag = f"SYN_{idx:05d}"
    else:
        r = solve(
            idx,
            policy="rrsc",
            use_facn=True,
            wall_timeout=300.0,
            max_sim_time=60000,
            device="cpu",
        )
        tag = f"SH{idx:02d}"
    valid = (
        bool(r.get("validate_ok"))
        and int(r.get("n_illegal_motion") or 0) == 0
        and int(r.get("n_collisions") or 0) == 0
    )
    done_ok = r.get("tasks_completed") == r.get("tasks_total")
    label = (
        "OK"
        if (valid and done_ok)
        else ("VALID_INCOMPLETE" if valid else "INVALID")
    )
    return {
        "label": label,
        "id": tag,
        "done": r.get("tasks_completed"),
        "total": r.get("tasks_total"),
        "sim": r.get("sim_time"),
        "valid": r.get("validate_ok"),
        "mot": r.get("n_illegal_motion"),
        "coll": r.get("n_collisions"),
        "wall": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    jobs = build_jobs()
    n_sh = sum(1 for k, _ in jobs if k == "SH")
    n_syn = sum(1 for k, _ in jobs if k == "SYN")
    print(f"jobs={len(jobs)} SH={n_sh} SYN={n_syn}", flush=True)
    rows: list[dict] = []
    fails: list[dict] = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run, j) for j in jobs]
        for fut in as_completed(futs):
            row = fut.result()
            rows.append(row)
            print(row["label"], json.dumps(row), flush=True)
            if row["label"] != "OK":
                fails.append(row)
    rows.sort(key=lambda r: r["id"])
    summary = {
        "n": len(rows),
        "n_ok": sum(1 for r in rows if r["label"] == "OK"),
        "n_valid_incomplete": sum(
            1 for r in rows if r["label"] == "VALID_INCOMPLETE"
        ),
        "n_invalid": sum(1 for r in rows if r["label"] == "INVALID"),
        "fails": fails,
        "rows": rows,
    }
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        "SUMMARY",
        json.dumps(
            {
                "n": summary["n"],
                "ok": summary["n_ok"],
                "valid_incomplete": summary["n_valid_incomplete"],
                "invalid": summary["n_invalid"],
                "out": str(OUT),
            }
        ),
        flush=True,
    )
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
