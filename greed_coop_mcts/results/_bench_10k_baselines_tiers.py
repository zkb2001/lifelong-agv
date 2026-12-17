"""Stratified easy/mid/hard baseline bench on SYN maps (PIBT/M0/PP/ECBS/Hier).

Default: N_PER_TIER maps per regime (seed-stable sample). Resume via JSONL.
RRSC+FACN-K full-10k numbers already exist in bench_10k_post_refactor.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPORTS = ROOT / "greed_coop_mcts" / "map_exports_synth"
OUT = ROOT / "greed_coop_mcts" / "results"
DEFAULT_JSONL = OUT / "bench_10k_baselines_tiers.jsonl"
DEFAULT_SUMMARY = OUT / "bench_10k_baselines_tiers_summary.json"
METHODS = ("pibt", "m0", "pp", "ecbs", "hier")
METHOD_LABEL = {
    "pibt": "PIBT",
    "m0": "M0",
    "pp": "PP",
    "ecbs": "ECBS",
    "hier": "Hier",
}


def _load_regimes() -> dict[str, list[int]]:
    idx = json.loads((EXPORTS / "index.json").read_text(encoding="utf-8"))
    by: dict[str, list[int]] = {"easy": [], "mid": [], "hard": []}
    for e in idx:
        r = str(e.get("regime") or "").lower()
        if r == "medium":
            r = "mid"
        if r in by:
            by[r].append(int(e["idx"]))
    for r in by:
        by[r] = sorted(set(by[r]))
    return by


def sample_ids(by: dict[str, list[int]], n_per: int, seed: int) -> dict[str, list[int]]:
    rng = random.Random(int(seed))
    out: dict[str, list[int]] = {}
    for r, ids in by.items():
        pick = list(ids)
        rng.shuffle(pick)
        out[r] = sorted(pick[: min(int(n_per), len(pick))])
    return out


def load_done(jsonl: Path) -> set[tuple[str, int]]:
    done: set[tuple[str, int]] = set()
    if not jsonl.is_file():
        return done
    with jsonl.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                done.add((str(row["method_id"]), int(row["idx"])))
            except Exception:
                continue
    return done


def run_one(payload: dict) -> dict:
    method = str(payload["method"])
    idx = int(payload["idx"])
    regime = str(payload["regime"])
    wall = float(payload["wall"])
    sim = int(payload["sim"])
    os.environ["PYTHONHASHSEED"] = "0"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    meta = dict(load_synth_meta(idx))
    meta["n_tasks"] = 100
    meta["max_sim_time"] = sim
    meta["wall_timeout"] = wall
    sid = f"SYN_{idx:05d}_{method}"
    meta["id"] = sid
    t0 = time.perf_counter()
    err = None
    rep: dict = {}
    try:
        if method == "pibt":
            from ml_research.benchmarks.pibt_mapd.solve_pibt import solve_pibt

            rep = solve_pibt(
                idx,
                meta=meta,
                wall_timeout=wall,
                max_sim_time=sim,
                progress_every=50_000,
            )
        elif method == "m0":
            os.environ["AGV_M0_HANDOFF"] = "0"
            from ml_research.benchmarks.coord_custom_ai.solve_ecbs import solve_ecbs

            rep = solve_ecbs(
                slot=idx,
                meta=dict(meta),
                max_tasks=0,
                max_active=6,
                weight=1.5,
                time_limit=35.0,
                plan="joint",
                pipeline=True,
                turn_aware=True,
                use_hierarchical=False,
                use_swapnet=False,
                legacy_wave_ecbs=False,
                traffic_recovery=False,
                allow_mode_switch=False,
            )
        elif method == "pp":
            from ml_research.benchmarks.allocators import allocator_priority_planning
            from ml_research.benchmarks.coord_custom_ai.compare_100 import _run_engine

            rep, _w = _run_engine(
                method_id="pp",
                meta=meta,
                max_sim_time=sim,
                wall_timeout=wall,
                allocator=allocator_priority_planning,
            )
        elif method == "ecbs":
            os.environ["AGV_M0_HANDOFF"] = "0"
            from ml_research.benchmarks.coord_custom_ai.solve_ecbs import solve_ecbs

            m = dict(meta)
            m["legacy_wave_ecbs"] = True
            m["allow_mode_switch"] = False
            m["m0_handoff_enabled"] = False
            m["progress_every"] = 200
            rep = solve_ecbs(
                slot=idx,
                meta=m,
                max_tasks=0,
                max_active=6,
                weight=1.5,
                time_limit=35.0,
                plan="joint",
                pipeline=True,
                turn_aware=True,
                use_hierarchical=False,
                hierarchical_force=False,
                use_swapnet=False,
                legacy_wave_ecbs=True,
                joint_core="ecbs",
                traffic_recovery=False,
                allow_mode_switch=False,
                plan_horizon=24,
                exec_horizon=12,
                wave_hard_cap=4,
            )
        elif method == "hier":
            os.environ["AGV_M0_HANDOFF"] = "1"
            os.environ["AGV_PROMOTE_ON_ASSIGN"] = "1"
            os.environ["AGV_STATION_MAX_UNLOADED"] = "1"
            os.environ["AGV_ASTAR_WALL_S"] = "0.20"
            os.environ["AGV_ASSIGN_FAIL_BUDGET"] = "4"
            os.environ["AGV_TRIED_TTL"] = "8"
            os.environ["AGV_QUIET_ASSIGN"] = "1"
            from ml_research.benchmarks.coord_custom_ai.compare_100 import _hier_meta
            from ml_research.benchmarks.coord_custom_ai.solve_ecbs import solve_ecbs

            m = _hier_meta(meta)
            m["progress_every"] = 200
            rep = solve_ecbs(
                slot=idx,
                meta=m,
                max_tasks=0,
                max_active=6,
                weight=1.5,
                time_limit=35.0,
                plan="joint",
                pipeline=True,
                turn_aware=True,
                use_hierarchical=True,
                hierarchical_force=False,
                use_swapnet=True,
                use_wavenet=False,
                legacy_wave_ecbs=True,
                joint_core="prioritized",
                traffic_recovery=False,
                allow_mode_switch=True,
                plan_horizon=24,
                exec_horizon=12,
                wave_hard_cap=4,
            )
        else:
            raise ValueError(method)
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
        rep = {}

    wall_s = float(rep.get("wall_seconds") or (time.perf_counter() - t0))
    done = int(rep.get("tasks_completed") or 0)
    total = int(rep.get("tasks_total") or 100)
    sim_t = rep.get("sim_time")
    valid = bool(rep.get("validate_ok")) if "validate_ok" in rep else None
    # PP path may lack validate_ok; treat missing as unknown→False for strict VALID count
    if valid is None:
        # conflict counters if present
        if err is None and int(rep.get("n_collisions") or 0) == 0 and int(
            rep.get("n_swaps") or 0
        ) == 0:
            valid = True
        else:
            valid = False if err is None else False
    full = bool(valid) and done == total and err is None
    return {
        "method_id": method,
        "method": METHOD_LABEL[method],
        "idx": idx,
        "id": f"SYN_{idx:05d}",
        "regime": regime,
        "done": done,
        "total": total,
        "sim": sim_t,
        "wall": round(wall_s, 2),
        "valid": bool(valid),
        "full100": full,
        "err": err,
    }


def summarize(jsonl: Path) -> dict:
    from collections import defaultdict

    rows: list[dict] = []
    with jsonl.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    # also fold RRSC full 10k
    rrsc_path = OUT / "bench_10k_post_refactor.jsonl"
    regimes = {
        e["id"]: e["regime"]
        for e in json.loads((EXPORTS / "index.json").read_text(encoding="utf-8"))
    }
    if rrsc_path.is_file():
        for line in rrsc_path.open(encoding="utf-8"):
            r = json.loads(line)
            sid = str(r["id"])
            reg = str(regimes.get(sid) or "unknown")
            if reg == "medium":
                reg = "mid"
            ok = r.get("label") == "OK"
            rows.append(
                {
                    "method_id": "rrsc",
                    "method": "RRSC+FACN-K",
                    "idx": int(sid.split("_")[1]),
                    "id": sid,
                    "regime": reg,
                    "done": int(r.get("done") or 0),
                    "total": int(r.get("total") or 100),
                    "sim": r.get("sim"),
                    "wall": r.get("wall"),
                    "valid": bool(r.get("valid")),
                    "full100": ok,
                    "err": r.get("err"),
                }
            )

    def avg(xs: list[float]) -> float | None:
        return round(sum(xs) / len(xs), 1) if xs else None

    table: list[dict] = []
    by = defaultdict(list)
    for r in rows:
        by[(r["method"], r["regime"])].append(r)
        by[(r["method"], "ALL")].append(r)

    order_m = ["PIBT", "M0", "PP", "ECBS", "Hier", "RRSC+FACN-K"]
    order_r = ["easy", "mid", "hard", "ALL"]
    for m in order_m:
        for reg in order_r:
            rs = by.get((m, reg)) or []
            if not rs:
                continue
            n = len(rs)
            full = sum(1 for r in rs if r.get("full100"))
            valid = sum(1 for r in rs if r.get("valid"))
            dones = [float(r.get("done") or 0) for r in rs]
            # avg_sim/wall over all maps with a recorded sim (matches SH-style
            # incomplete baselines); dagger in report when full < n.
            sims = [float(r["sim"]) for r in rs if r.get("sim") is not None]
            walls = [float(r["wall"]) for r in rs if r.get("wall") is not None]
            table.append(
                {
                    "method": m,
                    "regime": "medium" if reg == "mid" else reg,
                    "maps": n,
                    "full100": f"{full}/{n}",
                    "VALID": f"{valid}/{n}",
                    "avg_done": avg(dones),
                    "avg_sim": avg(sims),
                    "avg_wall": avg(walls),
                    "n_full": full,
                    "n_valid": valid,
                }
            )
    summary = {"n_rows_baselines_only": sum(1 for r in rows if r["method_id"] != "rrsc"), "table": table}
    DEFAULT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-tier", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--wall", type=float, default=600.0)
    ap.add_argument("--sim", type=int, default=80000)
    ap.add_argument(
        "--methods",
        type=str,
        default="pibt,m0,pp,ecbs,hier",
        help="comma list",
    )
    ap.add_argument("--jsonl", type=str, default=str(DEFAULT_JSONL))
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    jsonl = Path(args.jsonl)
    OUT.mkdir(parents=True, exist_ok=True)

    if args.summarize_only:
        s = summarize(jsonl)
        print(json.dumps(s, indent=2, ensure_ascii=False))
        return 0

    by = _load_regimes()
    samples = sample_ids(by, args.n_per_tier, args.seed)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in methods:
        if m not in METHODS:
            raise SystemExit(f"bad method {m}")

    jobs = []
    for regime, ids in samples.items():
        for idx in ids:
            for method in methods:
                jobs.append(
                    {
                        "method": method,
                        "idx": idx,
                        "regime": regime,
                        "wall": float(args.wall),
                        "sim": int(args.sim),
                    }
                )

    done = load_done(jsonl)
    pending = [j for j in jobs if (j["method"], j["idx"]) not in done]
    print(
        f"[baselines-tiers] methods={methods} n_per_tier={args.n_per_tier} "
        f"jobs={len(jobs)} pending={len(pending)} workers={args.workers} "
        f"wall={args.wall} -> {jsonl.name}",
        flush=True,
    )
    if not pending:
        summarize(jsonl)
        print("nothing pending; summary refreshed", flush=True)
        return 0

    t_all = time.perf_counter()
    n_done = 0
    snap = OUT / "bench_10k_baselines_tiers_snapshot.json"
    with jsonl.open("a", encoding="utf-8") as out, ProcessPoolExecutor(
        max_workers=max(1, int(args.workers))
    ) as ex:
        futs = {ex.submit(run_one, j): j for j in pending}
        for fut in as_completed(futs):
            row = fut.result()
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            n_done += 1
            if n_done % 10 == 0 or n_done == len(pending):
                print(
                    f"  [{n_done}/{len(pending)}] {row['method']} "
                    f"{row['id']} {row['regime']} done={row['done']} "
                    f"full={row['full100']} wall={row['wall']}",
                    flush=True,
                )
            # Progressive summary every 25 completions (and at end).
            if n_done % 25 == 0 or n_done == len(pending):
                try:
                    s = summarize(jsonl)
                    snap.write_text(
                        json.dumps(
                            {
                                "pending_total": len(pending),
                                "completed_this_run": n_done,
                                "elapsed_min": round(
                                    (time.perf_counter() - t_all) / 60, 2
                                ),
                                "table": s.get("table"),
                            },
                            indent=2,
                            ensure_ascii=False,
                        ),
                        encoding="utf-8",
                    )
                    print(
                        f"  [snapshot] wrote {snap.name} + {DEFAULT_SUMMARY.name}",
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"  [snapshot] failed: {exc}", flush=True)
    summarize(jsonl)
    print(
        f"[baselines-tiers] finished pending={len(pending)} "
        f"elapsed_min={round((time.perf_counter()-t_all)/60,2)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
