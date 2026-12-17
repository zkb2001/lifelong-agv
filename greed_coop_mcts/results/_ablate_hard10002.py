"""Ablate dense-hard SYN_10002 under a few configs (short wall)."""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1.pt"


def run(cfg: dict) -> dict:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = str(cfg.get("ll", "full"))
    if cfg.get("facn", True):
        os.environ["GREED_FACN_CKPT"] = str(CKPT)
    else:
        os.environ.pop("GREED_FACN_CKPT", None)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from greed_coop_mcts.synth_maps.generate import load_synth_meta
    from greed_coop_mcts.solve import solve

    meta = dict(load_synth_meta(10002))
    meta["n_tasks"] = 100
    t0 = time.perf_counter()
    kw = dict(
        meta=meta,
        policy="rrsc",
        use_facn=bool(cfg.get("facn", True)),
        wall_timeout=float(cfg.get("wall", 150)),
        max_sim_time=int(cfg.get("max_sim", 12000)),
        device="cpu",
    )
    if cfg.get("k") is not None:
        kw["force_fleet_cap"] = int(cfg["k"])
    r = solve(10002, **kw)
    return {
        "cfg": cfg,
        "done": r.get("tasks_completed"),
        "total": r.get("tasks_total"),
        "sim": r.get("sim_time"),
        "valid": r.get("validate_ok"),
        "k": r.get("base_fleet_busy"),
        "wall": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    cfgs = [
        {"name": "facn_full", "facn": True, "ll": "full"},
        {"name": "facn_off_ll", "facn": True, "ll": "off"},
        {"name": "nofacn_full", "facn": False, "ll": "full"},
        {"name": "k3_full", "facn": True, "ll": "full", "k": 3},
        {"name": "k4_full", "facn": True, "ll": "full", "k": 4},
        {"name": "k2_full", "facn": True, "ll": "full", "k": 2},
    ]
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(run, c): c for c in cfgs}
        for f in as_completed(futs):
            row = f.result()
            print(json.dumps(row), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
