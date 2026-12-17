"""Retest known hard maps, then scan SYN until N VALID_INCOMPLETE found."""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1.pt"
EXPORTS = ROOT / "greed_coop_mcts" / "map_exports_synth"
OUT = ROOT / "greed_coop_mcts" / "results" / "vi_hunt_stop10_v12.jsonl"
SUMMARY_OUT = ROOT / "greed_coop_mcts" / "results" / "vi_hunt_stop10_v12_summary.json"
# Full 10k: set GREED_HUNT_STOP_VI=0 (or omit early stop). Default 10 for debug hunts.
STOP_VI = 10
WALL = 700.0
SIM = 80000

PRIORITY = [
    # v8 residual + sticky-upgrade / force-rotate targets
    16620,
    19790,
    19951,
    14228,
    15448,
    11605,
    10760,
    19439,
    15543,
    # v2 late-99 cluster (regression guards)
    10096,
    10402,
    11236,
    11240,
    11987,
    12258,
    12520,
    13189,
    13487,
    # older regression / recently fixed guards
    11344,
    11260,
    10361,
    10613,
    12755,
    11515,
    11015,
    10607,
    10662,
    10594,
    10079,
]


def run_one(idx: int, wall: float = WALL, sim: int = SIM) -> dict:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_FACN_CKPT"] = str(CKPT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from greed_coop_mcts.solve import solve
    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    t0 = time.perf_counter()
    meta = dict(load_synth_meta(idx))
    meta["n_tasks"] = 100
    try:
        r = solve(
            idx,
            meta=meta,
            policy="rrsc",
            use_facn=True,
            wall_timeout=float(wall),
            max_sim_time=int(sim),
            device="cpu",
        )
        err = None
    except Exception as exc:  # noqa: BLE001
        r = {}
        err = f"{type(exc).__name__}: {exc}"
    mot = int(r.get("n_illegal_motion") or 0)
    coll = int(r.get("n_collisions") or 0)
    swap = int(r.get("n_swaps") or 0)
    wall_hits = int(r.get("n_hard_wall") or 0)
    if "validate_ok" in r:
        valid = bool(r.get("validate_ok")) and err is None
    else:
        valid = (
            mot == 0
            and coll == 0
            and swap == 0
            and wall_hits == 0
            and err is None
        )
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    if err:
        label = "ERROR"
    elif valid and done == total and total > 0:
        label = "OK"
    elif valid:
        label = "VALID_INCOMPLETE"
    else:
        label = "INVALID"
    return {
        "label": label,
        "id": f"SYN_{idx:05d}",
        "done": done,
        "total": total,
        "sim": r.get("sim_time"),
        "wall": round(time.perf_counter() - t0, 2),
        "validate_ok": bool(r.get("validate_ok")) if r else False,
        "validate_summary": r.get("validate_summary"),
        "validate_mode": r.get("validate_mode"),
        "mot": mot,
        "coll": coll,
        "swap": swap,
        "hard_wall": wall_hits,
        "err": err,
    }


def all_ids() -> list[int]:
    ids = []
    for p in EXPORTS.glob("SYN_*.json"):
        try:
            ids.append(int(p.stem.split("_")[1]))
        except Exception:
            pass
    return sorted(set(ids))


def main() -> int:
    workers = max(4, (os.cpu_count() or 8) // 2)
    # 0 / negative => run full catalog (no early stop on VI).
    stop_vi = int(os.environ.get("GREED_HUNT_STOP_VI", str(STOP_VI)))
    early_stop = stop_vi > 0
    ids = list(PRIORITY)
    for i in all_ids():
        if i not in ids:
            ids.append(i)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.is_file():
        OUT.unlink()
    print(
        f"[hunt] workers={workers} stop_vi={stop_vi if early_stop else 'off'} "
        f"wall={WALL} sim={SIM} n_ids={len(ids)} out={OUT.name}",
        flush=True,
    )
    n_ok = n_vi = n_inv = n_err = 0
    vi_ids: list[str] = []
    finished = 0
    stop = False
    with OUT.open("a", encoding="utf-8") as out, ProcessPoolExecutor(
        max_workers=workers
    ) as ex:
        wave = max(workers * 2, 16)
        cursor = 0
        while cursor < len(ids) and not stop:
            batch = ids[cursor : cursor + wave]
            cursor += len(batch)
            futs = {ex.submit(run_one, i): i for i in batch}
            for fut in as_completed(futs):
                row = fut.result()
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                finished += 1
                lab = row["label"]
                if lab == "OK":
                    n_ok += 1
                elif lab == "VALID_INCOMPLETE":
                    n_vi += 1
                    vi_ids.append(row["id"])
                elif lab == "INVALID":
                    n_inv += 1
                else:
                    n_err += 1
                if lab != "OK" or finished % 20 == 0:
                    print(
                        f"[{finished}] {lab} {row['id']} "
                        f"done={row['done']}/{row['total']} "
                        f"wall={row['wall']} "
                        f"ok={n_ok} vi={n_vi} inv={n_inv} err={n_err}",
                        flush=True,
                    )
                if early_stop and n_vi >= stop_vi:
                    stop = True
                    print(
                        f"[hunt] STOP reached vi={n_vi} ids={vi_ids}",
                        flush=True,
                    )
                    break
            if stop:
                for fut in futs:
                    fut.cancel()
                break
    summary = {
        "finished": finished,
        "ok": n_ok,
        "valid_incomplete": n_vi,
        "invalid": n_inv,
        "error": n_err,
        "vi_ids": vi_ids,
        "stopped_at_vi_quota": stop,
        "wall_timeout": WALL,
        "max_sim_time": SIM,
        "jsonl": str(OUT),
    }
    print("SUMMARY", json.dumps(summary), flush=True)
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
