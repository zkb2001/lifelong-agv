"""Phase1 / stack A/B: hard5 + hard120 Urgent SLA vs syn10k_urgent baseline.

Reports timeout_rate, avg sim (full100), full100 rate.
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
HARD120 = OUT / "hard120_urgent_idxs.json"
CKPT = ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1_2.pt"
HARD5 = [13541, 14613, 18665, 19426, 19431]


def _run_one(payload: dict) -> dict:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_URGENT_PROMOTE"] = "1"
    os.environ["GREED_FACN_CKPT"] = str(payload["ckpt"])
    os.environ["GREED_DOWNGRADE"] = "stagenet"
    os.environ["GREED_ASSIGN_RL"] = "0"
    # Phase toggles
    if payload.get("rank_ckpt"):
        os.environ["GREED_ASSIGN_RANK"] = "1"
        os.environ["GREED_ASSIGN_RANK_CKPT"] = str(payload["rank_ckpt"])
    else:
        os.environ["GREED_ASSIGN_RANK"] = "0"
    if payload.get("pace"):
        os.environ["GREED_PACE"] = "1"
        if payload.get("pace_ckpt"):
            os.environ["GREED_PACE_CKPT"] = str(payload["pace_ckpt"])
    else:
        os.environ["GREED_PACE"] = "0"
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
            result_tag=str(payload.get("tag") or "phase1_ab"),
        )
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    return {
        "idx": idx,
        "done": done,
        "total": total,
        "sim": r.get("sim_time"),
        "wall": round(time.perf_counter() - t0, 2),
        "valid": bool(r.get("validate_ok")) if r else False,
        "full100": bool(done >= total and total > 0),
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
    ap.add_argument("--set", type=str, default="hard5", choices=["hard5", "hard120", "both"])
    ap.add_argument("--ckpt", type=str, default=str(CKPT))
    ap.add_argument("--rank-ckpt", type=str, default="")
    ap.add_argument("--pace", action="store_true")
    ap.add_argument("--pace-ckpt", type=str, default="")
    ap.add_argument("--tag", type=str, default="phase1_ab")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    idxs: list[int] = []
    if args.set in ("hard5", "both"):
        idxs.extend(HARD5)
    if args.set in ("hard120", "both"):
        if HARD120.is_file():
            idxs.extend(json.loads(HARD120.read_text(encoding="utf-8"))["idxs"])
        else:
            # fallback: worst from baseline
            base_all = []
            if BASE_JSONL.is_file():
                with BASE_JSONL.open(encoding="utf-8") as f:
                    for line in f:
                        base_all.append(json.loads(line))
                base_all.sort(
                    key=lambda r: (
                        -float(r.get("urgent_timeout_rate") or 0),
                        -float(r.get("sim") or 0),
                    )
                )
                idxs.extend(int(r["idx"]) for r in base_all[:120])
    idxs = sorted(set(int(i) for i in idxs))

    ckpt = Path(args.ckpt)
    if not ckpt.is_file():
        ckpt = ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1_2.pt"
    base = _load_baseline(idxs)
    payloads = [
        {
            "idx": i,
            "ckpt": str(ckpt),
            "sim": int(args.sim),
            "wall": float(args.wall),
            "rank_ckpt": str(args.rank_ckpt or ""),
            "pace": bool(args.pace),
            "pace_ckpt": str(args.pace_ckpt or ""),
            "tag": str(args.tag),
        }
        for i in idxs
    ]
    print(
        f"[phase-ab] set={args.set} n={len(payloads)} workers={args.workers} "
        f"ckpt={ckpt.name} rank={bool(args.rank_ckpt)} pace={bool(args.pace)}",
        flush=True,
    )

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
                f" sim={r.get('sim')} full100={r.get('full100')}"
                f" steal={r['n_urgent_steal']} wall={r['wall']}s"
                + (f" ERR={r['err']}" if r.get("err") else ""),
                flush=True,
            )

    rows.sort(key=lambda x: int(x["idx"]))
    ok = [r for r in rows if r.get("ok")]
    to_new = [float(r["urgent_timeout_rate"]) for r in ok]
    to_old = [
        float(base[int(r["idx"])].get("urgent_timeout_rate") or 0)
        for r in ok
        if int(r["idx"]) in base
    ]
    sims_full = [
        float(r["sim"])
        for r in ok
        if r.get("full100") and r.get("sim") is not None
    ]
    old_sims = [
        float(base[int(r["idx"])].get("sim") or 0)
        for r in ok
        if r.get("full100")
        and int(r["idx"]) in base
        and base[int(r["idx"])].get("sim") is not None
    ]
    mean_new = sum(to_new) / max(1, len(to_new))
    mean_old = sum(to_old) / max(1, len(to_old))
    rel = (mean_old - mean_new) / mean_old if mean_old > 1e-9 else 0.0
    summary = {
        "tag": args.tag,
        "set": args.set,
        "n": len(rows),
        "n_ok": len(ok),
        "timeout_rate_mean_new": round(mean_new, 6),
        "timeout_rate_mean_old": round(mean_old, 6),
        "timeout_rel_drop": round(rel, 6),
        "full100_rate": round(
            sum(1 for r in ok if r.get("full100")) / max(1, len(ok)), 6
        ),
        "avg_sim_full": round(sum(sims_full) / max(1, len(sims_full)), 2)
        if sims_full
        else None,
        "avg_sim_full_old": round(sum(old_sims) / max(1, len(old_sims)), 2)
        if old_sims
        else None,
        "sum_steal": int(sum(int(r.get("n_urgent_steal") or 0) for r in rows)),
        "ckpt": str(ckpt),
        "rows": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    outp = Path(args.out) if args.out else OUT / f"{args.tag}_{args.set}.json"
    outp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[phase-ab] to_new={summary['timeout_rate_mean_new']:.4f} "
        f"to_old={summary['timeout_rate_mean_old']:.4f} "
        f"rel_drop={summary['timeout_rel_drop']:.3f} "
        f"full100={summary['full100_rate']:.3f} "
        f"sim_full={summary['avg_sim_full']} → {outp}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
