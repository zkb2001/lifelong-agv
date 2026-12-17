"""Solve 5 random SYN hard maps with traj and render MP4s for inspection."""
from __future__ import annotations

import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from greed_coop_mcts.paths import RESULTS, TRAJ
from ml_research.tools.render_video import render_mp4

EXPORTS = ROOT / "greed_coop_mcts" / "map_exports_synth"
OUT_DIR = RESULTS / "videos" / "hard5_inspect"
SEC_PER_SIM = 0.05  # hard sims long; keep playback watchable
SEED = 20261209
N = 5


def _hard_ids() -> list[int]:
    idx = json.loads((EXPORTS / "index.json").read_text(encoding="utf-8"))
    return sorted(
        {
            int(e["idx"])
            for e in idx
            if str(e.get("regime") or "").lower() == "hard"
        }
    )


def run_one(idx: int) -> dict:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["GREED_SKIP_TRAJ"] = "0"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    ckpt = ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1_1.pt"
    if not ckpt.is_file():
        ckpt = ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1.pt"
    os.environ["GREED_FACN_CKPT"] = str(ckpt)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from greed_coop_mcts.solve import solve
    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    meta = dict(load_synth_meta(idx))
    meta["n_tasks"] = 100
    sid = str(meta.get("id") or f"SYN_{idx:05d}")
    t0 = time.perf_counter()
    print(f"[solve] start {sid}", flush=True)
    try:
        r = solve(
            idx,
            meta=meta,
            policy="rrsc",
            use_facn=True,
            use_serial=True,
            wall_timeout=400.0,
            max_sim_time=80000,
            device="cpu",
            result_tag="hard5_mp4",
        )
    except Exception as e:  # noqa: BLE001
        return {"id": sid, "idx": idx, "ok": False, "err": f"{type(e).__name__}: {e}"}

    wall = round(time.perf_counter() - t0, 2)
    traj = Path(str(r.get("trajectory") or (TRAJ / f"{sid}_gcm.csv")))
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    sim = int(r.get("sim_time") or 0)
    valid = bool(r.get("validate_ok"))
    print(
        f"[solve] {sid} done={done}/{total} sim={sim} wall={wall}s "
        f"valid={valid} traj={traj.is_file()}",
        flush=True,
    )
    if not traj.is_file() or traj.stat().st_size < 1000:
        return {
            "id": sid,
            "idx": idx,
            "ok": False,
            "err": "traj missing",
            "done": done,
            "sim": sim,
            "wall": wall,
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{sid}_gcm.mp4"
    duration = max(45.0, min(180.0, float(sim) * float(SEC_PER_SIM)))
    print(f"[video] {sid} -> {out} duration={duration:.1f}s", flush=True)
    rc = render_mp4(
        traj,
        out,
        task_csv=Path(meta["task_csv"]),
        position_csv=Path(meta["position_csv"]),
        obstacles_json=Path(meta["map_json"]),
        speed=1.0,
        duration=float(duration),
    )
    ok = rc == 0 and out.is_file() and out.stat().st_size > 1000
    print(
        f"[video] {sid} {'OK' if ok else 'FAIL'} rc={rc} "
        f"size={out.stat().st_size // 1024 if out.is_file() else 0}KB",
        flush=True,
    )
    return {
        "id": sid,
        "idx": idx,
        "ok": ok,
        "done": done,
        "total": total,
        "sim": sim,
        "wall": wall,
        "valid": valid,
        "full100": done >= total and valid,
        "traj": str(traj),
        "mp4": str(out),
        "duration_s": duration,
        "rc": rc,
        "ckpt": str(ckpt),
    }


def main() -> int:
    hard = _hard_ids()
    rng = random.Random(SEED)
    pick = sorted(rng.sample(hard, min(N, len(hard))))
    print(f"[hard5] seed={SEED} pick={pick}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    # Sequential: traj+render is memory-heavy; avoid OOM.
    for idx in pick:
        rows.append(run_one(idx))

    summary = OUT_DIR / "summary.json"
    summary.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(rows, indent=2), flush=True)
    print(f"wrote {summary}", flush=True)
    for r in rows:
        if r.get("ok"):
            print(f"  MP4 {r['mp4']}", flush=True)
    return 0 if all(r.get("ok") for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
