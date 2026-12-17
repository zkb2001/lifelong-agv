"""Validate assign-RL ckpt on a stratified SYN10k sample vs rule baseline.

Target: ≥20% relative drop in urgent_timeout_rate on the sample.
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
sys.path.insert(0, str(ROOT))

OUT = ROOT / "greed_coop_mcts" / "results" / "ablation"
EXPORTS = ROOT / "greed_coop_mcts" / "map_exports_synth"
CKPT_ASSIGN = ROOT / "greed_coop_mcts" / "checkpoints" / "assign_policy_v1.pt"
CKPT_FACN = ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1_2.pt"
BASE_JSONL = OUT / "syn10k_urgent.jsonl"


def _sample_idxs(n: int, seed: int) -> list[tuple[int, str]]:
    idx = json.loads((EXPORTS / "index.json").read_text(encoding="utf-8"))
    by = {"easy": [], "mid": [], "hard": []}
    for e in idx:
        r = str(e.get("regime") or "").lower()
        if r == "medium":
            r = "mid"
        if r in by:
            by[r].append(int(e["idx"]))
    rng = random.Random(int(seed))
    # Equal per regime.
    per = max(1, int(n) // 3)
    out: list[tuple[int, str]] = []
    for reg in ("easy", "mid", "hard"):
        pool = sorted(by[reg])
        rng.shuffle(pool)
        for i in pool[:per]:
            out.append((i, reg))
    return out


def _run(payload: dict) -> dict:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_URGENT_PROMOTE"] = "1"
    os.environ["GREED_DOWNGRADE"] = "stagenet"
    os.environ["GREED_FACN_CKPT"] = str(payload["facn"])
    if payload.get("use_rl"):
        os.environ["GREED_ASSIGN_RL"] = "1"
        os.environ["GREED_ASSIGN_CKPT"] = str(payload["assign_ckpt"])
        os.environ["GREED_ASSIGN_EXPLORE"] = "0"
        # Mild rule blend at eval keeps SLA while net explores residual gains.
        os.environ["GREED_ASSIGN_RULE_BLEND"] = str(
            payload.get("rule_blend", 1.0)
        )
    else:
        os.environ.pop("GREED_ASSIGN_RL", None)
        os.environ.pop("GREED_ASSIGN_CKPT", None)
        os.environ.pop("GREED_ASSIGN_EXPLORE", None)
        os.environ.pop("GREED_ASSIGN_RULE_BLEND", None)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from greed_coop_mcts.solve import solve
    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    idx = int(payload["idx"])
    t0 = time.perf_counter()
    err = None
    r = {}
    try:
        meta = load_synth_meta(idx)
        r = solve(
            idx,
            meta=meta,
            policy="rrsc",
            device="cpu",
            wall_timeout=float(payload["wall"]),
            max_sim_time=int(payload["sim"]),
            use_facn=True,
            use_serial=True,
            use_ai_assign=True,
            use_assign_rl=bool(payload.get("use_rl")),
            assign_rl_ckpt=str(payload.get("assign_ckpt") or ""),
            result_tag="assign_rl_val",
            downgrade="stagenet",
        )
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    return {
        "idx": idx,
        "regime": payload["regime"],
        "variant": payload["variant"],
        "ok": err is None,
        "err": err,
        "done": int(r.get("tasks_completed") or 0),
        "total": int(r.get("tasks_total") or 100),
        "n_urgent": int(r.get("n_urgent") or 0),
        "n_urgent_timeout": int(r.get("n_urgent_timeout") or 0),
        "urgent_timeout_rate": float(r.get("urgent_timeout_rate") or 0.0),
        "urgent_avg_overtime": float(r.get("urgent_avg_overtime") or 0.0),
        "urgent_sum_overtime": int(r.get("urgent_sum_overtime") or 0),
        "assign_rl": bool(r.get("assign_rl")),
        "wall": round(time.perf_counter() - t0, 2),
    }


def _agg(rows: list[dict]) -> dict:
    nu = sum(int(r.get("n_urgent") or 0) for r in rows)
    nto = sum(int(r.get("n_urgent_timeout") or 0) for r in rows)
    sot = sum(int(r.get("urgent_sum_overtime") or 0) for r in rows)
    return {
        "maps": len(rows),
        "n_urgent": nu,
        "n_urgent_timeout": nto,
        "urgent_timeout_rate": round(nto / nu, 6) if nu else 0.0,
        "urgent_avg_overtime": round(sot / nto, 3) if nto else 0.0,
        "full100": sum(1 for r in rows if r.get("done", 0) >= r.get("total", 100)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120, help="total sample (~n/3 per regime)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--wall", type=float, default=180.0)
    ap.add_argument("--sim", type=int, default=20000)
    ap.add_argument("--assign-ckpt", type=str, default=str(CKPT_ASSIGN))
    args = ap.parse_args()

    idxs = _sample_idxs(int(args.n), int(args.seed))
    facn = CKPT_FACN if CKPT_FACN.is_file() else ROOT / "greed_coop_mcts/checkpoints/facn_k_v1.pt"
    assign_ckpt = Path(args.assign_ckpt)
    if not assign_ckpt.is_file():
        print(f"missing assign ckpt {assign_ckpt}", flush=True)
        return 1

    jobs = []
    for idx, reg in idxs:
        for variant, use_rl in (("rule", False), ("assign_rl", True)):
            jobs.append(
                {
                    "idx": idx,
                    "regime": reg,
                    "variant": variant,
                    "use_rl": use_rl,
                    "assign_ckpt": str(assign_ckpt),
                    "facn": str(facn),
                    "wall": float(args.wall),
                    "sim": int(args.sim),
                }
            )
    print(
        f"[val] maps={len(idxs)} jobs={len(jobs)} workers={args.workers} "
        f"ckpt={assign_ckpt.name}",
        flush=True,
    )
    rows = []
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = {ex.submit(_run, j): j for j in jobs}
        n = 0
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            n += 1
            if n % 20 == 0 or r.get("err"):
                print(
                    f"[val] {n}/{len(jobs)} {r['variant']} SYN_{r['idx']} "
                    f"to={r['urgent_timeout_rate']:.3f} err={r.get('err')}",
                    flush=True,
                )

    by = {"rule": [], "assign_rl": []}
    for r in rows:
        if r.get("ok"):
            by[r["variant"]].append(r)
    summary = {
        "n_maps": len(idxs),
        "rule": _agg(by["rule"]),
        "assign_rl": _agg(by["assign_rl"]),
    }
    tr = summary["rule"]["urgent_timeout_rate"]
    ta = summary["assign_rl"]["urgent_timeout_rate"]
    rel = (tr - ta) / tr if tr > 1e-9 else 0.0
    summary["rel_timeout_reduction"] = round(rel, 6)
    summary["hit_20pct"] = bool(rel >= 0.20)
    OUT.mkdir(parents=True, exist_ok=True)
    outp = OUT / "assign_rl_val_summary.json"
    outp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "assign_rl_val.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    print(
        f"[val] timeout {tr:.4f} -> {ta:.4f} rel_reduction={rel:.1%} "
        f"hit_20pct={summary['hit_20pct']} → {outp}",
        flush=True,
    )
    return 0 if summary["hit_20pct"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
