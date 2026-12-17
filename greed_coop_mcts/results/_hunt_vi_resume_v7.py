"""Resume v7 hunt: skip finished ids, append until stop@10 VI or full scan."""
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
OUT = ROOT / "greed_coop_mcts" / "results" / "vi_hunt_stop10_v7.jsonl"
SUMMARY_OUT = ROOT / "greed_coop_mcts" / "results" / "vi_hunt_stop10_v7_summary.json"
STOP_VI = 10

PRIORITY = [
    16620,
    19951,
    19790,
    11605,
    10760,
    19439,
    15543,
    14228,
    15448,
    10096,
    10402,
    11236,
    11240,
    11987,
    12258,
    12520,
    13189,
    13487,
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


def run_one(idx: int, wall: float = 700.0, sim: int = 80000) -> dict:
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


def load_done(path: Path) -> tuple[dict[str, dict], set[int], list[str], dict]:
    by_id: dict[str, dict] = {}
    counts = {"OK": 0, "VALID_INCOMPLETE": 0, "INVALID": 0, "ERROR": 0}
    vi_ids: list[str] = []
    if path.is_file():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            # keep last row per id
            by_id[row["id"]] = row
    for row in by_id.values():
        lab = row["label"]
        counts[lab] = counts.get(lab, 0) + 1
        if lab == "VALID_INCOMPLETE":
            vi_ids.append(row["id"])
    done_idx = {int(i.split("_")[1]) for i in by_id}
    # retry ERROR ids
    for i, row in list(by_id.items()):
        if row["label"] == "ERROR":
            done_idx.discard(int(i.split("_")[1]))
            counts["ERROR"] = max(0, counts.get("ERROR", 0) - 1)
    return by_id, done_idx, vi_ids, counts


def main() -> int:
    workers = max(4, (os.cpu_count() or 8) // 2)
    stop_vi = int(os.environ.get("GREED_HUNT_STOP_VI", str(STOP_VI)))
    by_id, done_idx, vi_ids, counts = load_done(OUT)
    n_ok = counts.get("OK", 0)
    n_vi = counts.get("VALID_INCOMPLETE", 0)
    n_inv = counts.get("INVALID", 0)
    n_err = counts.get("ERROR", 0)
    finished = len(by_id) - sum(
        1 for r in by_id.values() if r["label"] == "ERROR"
    )

    ids = list(PRIORITY)
    for i in all_ids():
        if i not in ids:
            ids.append(i)
    todo = [i for i in ids if i not in done_idx]
    print(
        f"[hunt-resume] workers={workers} stop_vi={stop_vi} "
        f"done={finished} vi={n_vi} remain={len(todo)} "
        f"vi_ids={vi_ids}",
        flush=True,
    )
    if n_vi >= stop_vi:
        summary = {
            "finished": finished,
            "ok": n_ok,
            "valid_incomplete": n_vi,
            "invalid": n_inv,
            "error": n_err,
            "vi_ids": vi_ids,
            "stopped_at_vi_quota": True,
            "resumed": True,
            "jsonl": str(OUT),
        }
        print("SUMMARY", json.dumps(summary), flush=True)
        SUMMARY_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return 0

    stop = False
    with OUT.open("a", encoding="utf-8") as out, ProcessPoolExecutor(
        max_workers=workers
    ) as ex:
        wave = max(workers * 2, 16)
        cursor = 0
        while cursor < len(todo) and not stop:
            batch = todo[cursor : cursor + wave]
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
                if n_vi >= stop_vi:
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
        "resumed": True,
        "jsonl": str(OUT),
    }
    print("SUMMARY", json.dumps(summary), flush=True)
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
