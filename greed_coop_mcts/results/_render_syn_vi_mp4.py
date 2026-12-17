"""Solve SYN maps with traj, then render MP4 for VI inspection."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from greed_coop_mcts.paths import RESULTS, TRAJ
from greed_coop_mcts.solve import solve
from greed_coop_mcts.synth_maps.generate import load_synth_meta
from ml_research.tools.render_video import render_mp4

IDS = [19951, 19790]
OUT_DIR = RESULTS / "videos"
# VI sims are long (~15k–30k); 0.05 → ~12–25 min playback (vs SH default 0.2).
SEC_PER_SIM = 0.05


def run_one(idx: int) -> dict:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["GREED_SKIP_TRAJ"] = "0"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_FACN_CKPT"] = str(
        ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1.pt"
    )
    meta = dict(load_synth_meta(idx))
    meta["n_tasks"] = 100
    sid = str(meta.get("id") or f"SYN_{idx:05d}")
    t0 = time.perf_counter()
    print(f"[solve] start {sid}", flush=True)
    r = solve(
        idx,
        meta=meta,
        policy="rrsc",
        use_facn=True,
        wall_timeout=700.0,
        max_sim_time=80000,
        device="cpu",
    )
    wall = round(time.perf_counter() - t0, 2)
    traj = Path(str(r.get("trajectory") or (TRAJ / f"{sid}_gcm.csv")))
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    sim = int(r.get("sim_time") or 0)
    print(
        f"[solve] {sid} done={done}/{total} sim={sim} wall={wall} "
        f"traj={traj} exists={traj.is_file()}",
        flush=True,
    )
    if not traj.is_file() or traj.stat().st_size < 1000:
        return {"id": sid, "ok": False, "err": "traj missing", "traj": str(traj)}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{sid}_gcm.mp4"
    duration = max(30.0, float(sim) * float(SEC_PER_SIM))
    print(
        f"[video] {sid} -> {out.name} duration={duration:.1f}s "
        f"(sim*{SEC_PER_SIM})",
        flush=True,
    )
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
        f"size={out.stat().st_size // 1024 if out.is_file() else 0}KB "
        f"path={out}",
        flush=True,
    )
    return {
        "id": sid,
        "ok": ok,
        "done": done,
        "total": total,
        "sim": sim,
        "wall": wall,
        "traj": str(traj),
        "mp4": str(out),
        "duration": duration,
        "rc": rc,
    }


def main() -> int:
    rows = []
    for idx in IDS:
        rows.append(run_one(idx))
    summary = RESULTS / "syn_vi_mp4_summary.json"
    summary.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(rows), flush=True)
    print("wrote", summary, flush=True)
    return 0 if all(r.get("ok") for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
