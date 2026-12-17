"""Bench ~10k SYN synth-hard maps (map_exports_synth SYN_10001..20000).

Writes JSONL progressively so the run can be resumed / monitored.
Default: GREED_SKIP_TRAJ=1 for throughput; completion = done==total.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1.pt"
EXPORTS = ROOT / "greed_coop_mcts" / "map_exports_synth"
OUT_DIR = ROOT / "greed_coop_mcts" / "results"
DEFAULT_JSONL = OUT_DIR / "bench_10k_hard.jsonl"
DEFAULT_SUMMARY = OUT_DIR / "bench_10k_hard_summary.json"


def all_synth_ids() -> list[int]:
    ids: list[int] = []
    for p in EXPORTS.glob("SYN_*.json"):
        try:
            ids.append(int(p.stem.split("_")[1]))
        except Exception:
            pass
    return sorted(set(ids))


def hard_png_ids() -> list[int]:
    png = OUT_DIR / "synth_hard_png"
    ids: list[int] = []
    for p in png.glob("SYN_*.png"):
        try:
            ids.append(int(p.stem.split("_")[1]))
        except Exception:
            pass
    return sorted(set(ids))


def load_done(jsonl: Path) -> set[int]:
    done: set[int] = set()
    if not jsonl.is_file():
        return done
    with jsonl.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                done.add(int(str(row["id"]).split("_")[1]))
            except Exception:
                continue
    return done


def run_one(idx: int, skip_traj: bool, wall: float, sim: int) -> dict:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["GREED_SKIP_TRAJ"] = "1" if skip_traj else "0"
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
    hard_wall = int(r.get("n_hard_wall") or 0)
    # Solver now runs online MAPD audit even when GREED_SKIP_TRAJ=1.
    if "validate_ok" in r:
        valid = bool(r.get("validate_ok")) and err is None
    else:
        valid = (
            mot == 0
            and coll == 0
            and swap == 0
            and hard_wall == 0
            and err is None
        )
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    done_ok = done == total and total > 0
    if err:
        label = "ERROR"
    elif valid and done_ok:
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
        "valid": bool(r.get("validate_ok")) if r else False,
        "validate_summary": r.get("validate_summary"),
        "validate_mode": r.get("validate_mode"),
        "mot": mot,
        "coll": coll,
        "swap": swap,
        "hard_wall": hard_wall,
        "wall": round(time.perf_counter() - t0, 2),
        "err": err,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--set",
        choices=("all10k", "hard_png"),
        default="all10k",
        help="all10k=SYN_10001..20000; hard_png=~3.3k rendered hard subset",
    )
    ap.add_argument("--workers", type=int, default=max(4, (os.cpu_count() or 8) // 2))
    ap.add_argument("--skip-traj", action="store_true", default=True)
    ap.add_argument("--full-traj", action="store_true", help="Disable SKIP_TRAJ")
    ap.add_argument("--wall", type=float, default=300.0)
    ap.add_argument("--sim", type=int, default=80000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jsonl", type=Path, default=DEFAULT_JSONL)
    ap.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    ap.add_argument("--resume", action="store_true", default=True)
    args = ap.parse_args()
    skip_traj = not bool(args.full_traj)

    ids = hard_png_ids() if args.set == "hard_png" else all_synth_ids()
    if args.limit and args.limit > 0:
        ids = ids[: int(args.limit)]

    args.jsonl.parent.mkdir(parents=True, exist_ok=True)
    already = load_done(args.jsonl) if args.resume else set()
    todo = [i for i in ids if i not in already]
    print(
        f"[bench10k] set={args.set} total_ids={len(ids)} "
        f"todo={len(todo)} done={len(already)} workers={args.workers} "
        f"skip_traj={int(skip_traj)} wall={args.wall} sim={args.sim}",
        flush=True,
    )
    if not todo:
        print("[bench10k] nothing to do", flush=True)
        return 0

    n_ok = n_vi = n_inv = n_err = 0
    # Seed counters from existing jsonl
    if args.jsonl.is_file():
        with args.jsonl.open(encoding="utf-8") as f:
            for line in f:
                try:
                    lab = json.loads(line).get("label")
                except Exception:
                    continue
                if lab == "OK":
                    n_ok += 1
                elif lab == "VALID_INCOMPLETE":
                    n_vi += 1
                elif lab == "INVALID":
                    n_inv += 1
                elif lab == "ERROR":
                    n_err += 1

    t_all = time.perf_counter()
    finished = 0
    with args.jsonl.open("a", encoding="utf-8") as out, ProcessPoolExecutor(
        max_workers=int(args.workers)
    ) as ex:
        futs = {
            ex.submit(run_one, i, skip_traj, args.wall, args.sim): i for i in todo
        }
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
            elif lab == "INVALID":
                n_inv += 1
            else:
                n_err += 1
            if lab != "OK" or finished % 25 == 0:
                rate = finished / max(1e-6, time.perf_counter() - t_all)
                eta = (len(todo) - finished) / max(1e-6, rate)
                print(
                    f"[{finished}/{len(todo)}] {lab} {row['id']} "
                    f"done={row['done']}/{row['total']} wall={row['wall']} "
                    f"ok={n_ok} vi={n_vi} inv={n_inv} err={n_err} "
                    f"rate={rate:.2f}/s eta={eta/60:.1f}m",
                    flush=True,
                )

    summary = {
        "set": args.set,
        "n_ids": len(ids),
        "n_rows": n_ok + n_vi + n_inv + n_err,
        "ok": n_ok,
        "valid_incomplete": n_vi,
        "invalid": n_inv,
        "error": n_err,
        "skip_traj": skip_traj,
        "workers": args.workers,
        "jsonl": str(args.jsonl),
        "elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
    }
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(summary), flush=True)
    return 0 if n_inv == 0 and n_err == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
