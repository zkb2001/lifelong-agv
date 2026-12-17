"""Hard-sample Urgent SLA eval after assign/priority upgrade.

Compares new runs vs prior syn10k_urgent.jsonl baselines for the same idxs.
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
sys.path.insert(0, str(ROOT))

OUT = ROOT / "greed_coop_mcts" / "results" / "ablation"
BASE_JSONL = OUT / "syn10k_urgent.jsonl"
CKPT = ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1_2.pt"
HARD5 = [13541, 14613, 18665, 19426, 19431]  # hard5_inspect summary


def _run_one(payload: dict) -> dict:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_URGENT_PROMOTE"] = "1"
    os.environ["GREED_FACN_CKPT"] = str(payload["ckpt"])
    # StageNet neural downgraded — SLA uses assign + teacher priority_boost.
    os.environ["GREED_DOWNGRADE"] = "stagenet"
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
            result_tag="urgent_sla_ab",
        )
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    return {
        "idx": idx,
        "done": int(r.get("tasks_completed") or 0),
        "total": int(r.get("tasks_total") or 100),
        "sim": r.get("sim_time"),
        "wall": round(time.perf_counter() - t0, 2),
        "valid": bool(r.get("validate_ok")) if r else False,
        "n_urgent": int(r.get("n_urgent") or 0),
        "n_urgent_timeout": int(r.get("n_urgent_timeout") or 0),
        "urgent_timeout_rate": float(r.get("urgent_timeout_rate") or 0.0),
        "urgent_avg_overtime": float(r.get("urgent_avg_overtime") or 0.0),
        "n_ai_assign": int(r.get("n_ai_assign") or 0),
        "n_urgent_steal": int(r.get("n_urgent_steal") or 0),
        "ok": err is None,
        "err": err,
    }


def _load_baseline(idxs: list[int]) -> dict[int, dict]:
    want = set(idxs)
    out: dict[int, dict] = {}
    if not BASE_JSONL.is_file():
        return out
    with BASE_JSONL.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            i = int(r.get("idx") or -1)
            if i in want:
                out[i] = r
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sim", type=int, default=12000)
    ap.add_argument("--wall", type=float, default=240.0)
    ap.add_argument(
        "--idxs",
        type=str,
        default="",
        help="comma idxs; default=worst8 hard + hard5",
    )
    args = ap.parse_args()

    if args.idxs.strip():
        idxs = [int(x) for x in args.idxs.split(",") if x.strip()]
    else:
        # Worst hard by prior timeout + hard5 inspect set.
        idxs = [
            11506,
            15202,
            11906,
            15569,
            14106,
            14552,
            15649,
            15766,
            *HARD5,
        ]
        idxs = sorted(set(idxs))

    ckpt = CKPT if CKPT.is_file() else ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1.pt"
    base = _load_baseline(idxs)
    payloads = [
        {"idx": i, "ckpt": str(ckpt), "sim": int(args.sim), "wall": float(args.wall)}
        for i in idxs
    ]
    print(f"[sla-ab] n={len(payloads)} workers={args.workers} ckpt={ckpt.name}", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = {ex.submit(_run_one, p): p["idx"] for p in payloads}
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            b = base.get(int(r["idx"]), {})
            print(
                f"  SYN_{r['idx']}: to={r['urgent_timeout_rate']:.3f}"
                f" (was {float(b.get('urgent_timeout_rate') or 0):.3f})"
                f" steal={r['n_urgent_steal']} ai={r['n_ai_assign']}"
                f" done={r['done']}/{r['total']} wall={r['wall']}s"
                + (f" ERR={r['err']}" if r.get("err") else ""),
                flush=True,
            )

    rows.sort(key=lambda x: int(x["idx"]))
    n = len(rows)
    to_new = [float(r["urgent_timeout_rate"]) for r in rows if r.get("ok")]
    to_old = [
        float(base[int(r["idx"])].get("urgent_timeout_rate") or 0)
        for r in rows
        if int(r["idx"]) in base and r.get("ok")
    ]
    summary = {
        "n": n,
        "n_ok": sum(1 for r in rows if r.get("ok")),
        "timeout_rate_mean_new": round(sum(to_new) / max(1, len(to_new)), 6),
        "timeout_rate_mean_old": round(sum(to_old) / max(1, len(to_old)), 6),
        "avg_overtime_new": round(
            sum(float(r["urgent_avg_overtime"]) for r in rows if r.get("ok"))
            / max(1, sum(1 for r in rows if r.get("ok"))),
            3,
        ),
        "sum_steal": int(sum(int(r.get("n_urgent_steal") or 0) for r in rows)),
        "rows": rows,
        "baseline_keys": sorted(base.keys()),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    outp = OUT / "urgent_sla_ab_hard.json"
    outp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[sla-ab] mean to_rate new={summary['timeout_rate_mean_new']:.4f}"
        f" old={summary['timeout_rate_mean_old']:.4f}"
        f" steals={summary['sum_steal']} → {outp}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
