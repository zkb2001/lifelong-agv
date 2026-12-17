"""A/B: legacy facn_k_v1 (22-d) vs enriched facn_k_v1_1 (30-d).

Suites:
  syn30  — seed-0 stratified n=30/tier (easy/mid/hard)
  sh20   — SH01–20
  both   — syn30 + sh20

Usage:
  python -m greed_coop_mcts.results._bench_facn_feat_ab --suite syn30 --workers 4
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
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "greed_coop_mcts" / "results" / "ablation"
EXPORTS = ROOT / "greed_coop_mcts" / "map_exports_synth"
CKPT_V1 = ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1.pt"
CKPT_V11 = ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1_1.pt"
DEFAULT_JSONL = OUT / "facn_feat_ab.jsonl"


def _syn_by_regime() -> dict[str, list[int]]:
    idx = json.loads((EXPORTS / "index.json").read_text(encoding="utf-8"))
    by: dict[str, list[int]] = {"easy": [], "mid": [], "hard": []}
    for e in idx:
        r = str(e.get("regime") or "").lower()
        if r == "medium":
            r = "mid"
        if r in by:
            by[r].append(int(e["idx"]))
    return {r: sorted(set(ids)) for r, ids in by.items()}


def _sample_syn(n_per: int, seed: int) -> dict[str, list[int]]:
    by = _syn_by_regime()
    rng = random.Random(int(seed))
    out: dict[str, list[int]] = {}
    for r, ids in by.items():
        pick = list(ids)
        rng.shuffle(pick)
        out[r] = sorted(pick[: min(int(n_per), len(pick))])
    return out


def _run_one(job: dict[str, Any]) -> dict[str, Any]:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_FACN_CKPT"] = str(job["ckpt"])
    os.environ.pop("GREED_DOWNGRADE", None)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from greed_coop_mcts.solve import solve
    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    t0 = time.perf_counter()
    err = None
    r: dict[str, Any] = {}
    try:
        if job["suite"] == "sh20":
            r = solve(
                int(job["id_num"]),
                policy="rrsc",
                device="cpu",
                wall_timeout=float(job.get("wall", 180.0)),
                max_sim_time=int(job.get("max_sim", 200000)),
                use_facn=True,
                use_serial=True,
                result_tag=str(job["variant"]),
            )
        else:
            meta = load_synth_meta(int(job["id_num"]))
            r = solve(
                int(job["id_num"]),
                meta=meta,
                policy="rrsc",
                device="cpu",
                wall_timeout=float(job.get("wall", 120.0)),
                max_sim_time=int(job.get("max_sim", 200000)),
                use_facn=True,
                use_serial=True,
                result_tag=str(job["variant"]),
            )
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    wall = time.perf_counter() - t0
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    valid = bool(r.get("validate_ok")) if r else False
    full100 = done >= total and valid and err is None
    return {
        "ok": err is None,
        "variant": job["variant"],
        "suite": job["suite"],
        "tier": job.get("tier"),
        "id": job.get("id"),
        "id_num": int(job["id_num"]),
        "done": done,
        "total": total,
        "sim": r.get("sim_time"),
        "wall": round(wall, 2),
        "valid": valid,
        "full100": full100,
        "error": err,
    }


def _summarize(rows: list[dict]) -> dict:
    out: dict[str, Any] = {}
    for var in sorted({r["variant"] for r in rows if r.get("ok") is not False}):
        sub = [r for r in rows if r.get("variant") == var and not r.get("error")]
        full = [r for r in sub if r.get("full100")]
        by_tier: dict[str, Any] = {}
        tiers = sorted({r.get("tier") for r in full if r.get("tier")})
        for tier in list(tiers) + ["ALL"]:
            ts = full if tier == "ALL" else [r for r in full if r.get("tier") == tier]
            if not ts:
                continue
            sims = [int(r["sim"]) for r in ts if r.get("sim") is not None]
            walls = [float(r["wall"]) for r in ts]
            by_tier[str(tier)] = {
                "n_full": len(ts),
                "avg_sim": (sum(sims) / len(sims)) if sims else None,
                "avg_wall": sum(walls) / len(walls),
            }
        out[var] = {
            "n": len(sub),
            "full100": len(full),
            "by_tier": by_tier,
        }
    # Paired Δsim on shared full100 ids
    v1 = {
        (r["suite"], r.get("tier"), r["id_num"]): r
        for r in rows
        if r.get("variant") == "v1" and r.get("full100") and r.get("sim") is not None
    }
    v11 = {
        (r["suite"], r.get("tier"), r["id_num"]): r
        for r in rows
        if r.get("variant") == "v1_1" and r.get("full100") and r.get("sim") is not None
    }
    keys = sorted(set(v1) & set(v11))
    if keys:
        dsims = [int(v11[k]["sim"]) - int(v1[k]["sim"]) for k in keys]
        out["paired"] = {
            "n": len(keys),
            "mean_dsim_v11_minus_v1": sum(dsims) / len(dsims),
            "v11_better": sum(1 for d in dsims if d < 0),
            "v11_worse": sum(1 for d in dsims if d > 0),
            "tie": sum(1 for d in dsims if d == 0),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["syn30", "sh20", "both"], default="syn30")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--wall", type=float, default=120.0)
    ap.add_argument("--max-sim", type=int, default=200000)
    ap.add_argument("--n-per", type=int, default=30)
    ap.add_argument("--jsonl", type=str, default=str(DEFAULT_JSONL))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    jsonl = Path(args.jsonl)
    if args.summarize_only:
        rows = [
            json.loads(ln)
            for ln in jsonl.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        summary = _summarize(rows)
        print(json.dumps(summary, indent=2))
        return 0

    if not CKPT_V1.is_file():
        print(f"missing {CKPT_V1}", flush=True)
        return 1
    if not CKPT_V11.is_file():
        print(f"missing {CKPT_V11} — train first", flush=True)
        return 1

    jobs: list[dict] = []
    variants = [("v1", CKPT_V1), ("v1_1", CKPT_V11)]
    if args.suite in ("syn30", "both"):
        tiers = _sample_syn(args.n_per, args.seed)
        for tier, ids in tiers.items():
            for sid in ids:
                for var, ckpt in variants:
                    jobs.append(
                        {
                            "variant": var,
                            "ckpt": str(ckpt),
                            "suite": "syn30",
                            "tier": tier,
                            "id": f"SYN_{sid}",
                            "id_num": int(sid),
                            "wall": args.wall,
                            "max_sim": args.max_sim,
                        }
                    )
    if args.suite in ("sh20", "both"):
        for sid in range(1, 21):
            for var, ckpt in variants:
                jobs.append(
                    {
                        "variant": var,
                        "ckpt": str(ckpt),
                        "suite": "sh20",
                        "tier": None,
                        "id": f"SH{sid:02d}",
                        "id_num": int(sid),
                        "wall": max(args.wall, 180.0),
                        "max_sim": args.max_sim,
                    }
                )

    done_keys = set()
    if jsonl.is_file():
        for ln in jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            done_keys.add((r.get("variant"), r.get("suite"), r.get("id_num")))

    todo = [
        j
        for j in jobs
        if (j["variant"], j["suite"], j["id_num"]) not in done_keys
    ]
    print(f"[ab] jobs={len(jobs)} todo={len(todo)} workers={args.workers}", flush=True)

    with jsonl.open("a", encoding="utf-8") as f, ProcessPoolExecutor(
        max_workers=int(args.workers)
    ) as ex:
        futs = {ex.submit(_run_one, j): j for j in todo}
        n = 0
        for fut in as_completed(futs):
            r = fut.result()
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            if n % 5 == 0 or r.get("error"):
                print(
                    f"[ab] {n}/{len(todo)} {r.get('variant')} "
                    f"{r.get('suite')}/{r.get('tier')} {r.get('id')} "
                    f"full={r.get('full100')} sim={r.get('sim')} "
                    f"err={r.get('error')}",
                    flush=True,
                )

    rows = [
        json.loads(ln)
        for ln in jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    summary = _summarize(rows)
    sum_path = jsonl.with_name(jsonl.stem + "_summary.json")
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[ab] wrote {sum_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
