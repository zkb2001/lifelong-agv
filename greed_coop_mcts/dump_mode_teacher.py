"""Sweep PureCtrl regimes per map; keep dual-best labels for ModeNet BC."""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

from greed_coop_mcts.mode_net import N_REGIMES, REGIMES, mode_feat_from_meta
from greed_coop_mcts.paths import CKPT, RESULTS

OUT = RESULTS / "mode_teacher"
HARD120 = RESULTS / "ablation" / "hard120_urgent_idxs.json"
HOLDOUT = RESULTS / "ablation" / "hard_holdout100_idxs.json"
FACN = CKPT / "facn_k_v1_2.pt"
FLEET = CKPT / "fleet_assign_v3_best_dual.pt"
BASE = (
    Path(__file__).resolve().parents[2]
    / "final_version"
    / "greed_coop_mcts"
    / "results"
    / "ablation"
    / "syn10k_urgent.jsonl"
)


def _load_base(idxs: List[int]) -> Dict[int, dict]:
    want = set(int(i) for i in idxs)
    out: Dict[int, dict] = {}
    if not BASE.is_file():
        return out
    with BASE.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            i = int(rec.get("idx") or -1)
            if i in want:
                out[i] = rec
    return out


def _score(r: dict, base: Optional[dict]) -> float:
    to = float(r.get("urgent_timeout_rate") or 0.0)
    sim = float(r.get("sim") or 1e9)
    full = bool(r.get("full100"))
    valid = bool(r.get("valid"))
    s = -20.0 * to - 0.001 * sim
    s += 5.0 if full else -20.0
    s += 2.0 if valid else -5.0
    if base:
        bt = float(base.get("urgent_timeout_rate") or 0.0)
        bsim = float(base.get("sim") or sim)
        if bt > 1e-9:
            s += 40.0 * (bt - to) / bt
        if full and bsim > 0:
            s += 15.0 * (bsim - sim) / bsim
    return float(s)


def _run_one(payload: dict) -> dict:
    os.environ["PYTHONHASHSEED"] = str(int(payload.get("seed", 0)))
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_URGENT_PROMOTE"] = "1"
    os.environ["GREED_DOWNGRADE"] = "stagenet"
    os.environ["GREED_ASSIGN_RANK"] = "0"
    os.environ["GREED_PACE"] = "0"
    os.environ["GREED_ASSIGN_PURE"] = "1"
    os.environ["GREED_PURE_CTRL"] = "1"
    os.environ["GREED_PURE_MEET"] = "0"
    os.environ["GREED_PURE_MO_AMP"] = "1.0"
    os.environ["GREED_PURE_MO_BASE"] = "1.0"
    os.environ.pop("GREED_ASSIGN_AB", None)
    os.environ.pop("GREED_ASSIGN_ORACLE", None)
    os.environ.pop("GREED_ASSIGN_RL", None)
    os.environ.pop("GREED_PURE_HARD_STEAL", None)
    os.environ.pop("GREED_FACN_DUAL", None)
    os.environ["GREED_FACN_CKPT"] = str(payload["facn"])
    os.environ["GREED_ASSIGN_CKPT"] = str(payload["fleet"])

    from greed_coop_mcts.mode_net import apply_regime, restore_env
    from greed_coop_mcts.solve import solve
    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    rid = int(payload["regime_id"])
    prev = apply_regime(rid, facn_dual_ckpt=CKPT / "facn_k_dual_v1.pt")
    idx = int(payload["idx"])
    t0 = time.perf_counter()
    err = None
    r: Dict[str, Any] = {}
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
            result_tag=f"mode_r{rid}",
            downgrade="stagenet",
        )
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    finally:
        restore_env(prev)
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    return {
        "idx": idx,
        "regime_id": rid,
        "regime": REGIMES[rid]["name"],
        "err": err,
        "urgent_timeout_rate": float(r.get("urgent_timeout_rate") or 0.0),
        "urgent_avg_overtime": float(r.get("urgent_avg_overtime") or 0.0),
        "sim": r.get("sim_time"),
        "valid": bool(r.get("validate_ok")),
        "full100": bool(done >= total and total > 0),
        "done": done,
        "total": total,
        "wall": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-maps", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--wall", type=float, default=140.0)
    ap.add_argument("--sim", type=int, default=80000)
    ap.add_argument(
        "--set", type=str, default="hard", choices=["hard5", "hard30", "hard", "hard120"]
    )
    ap.add_argument("--regimes", type=str, default="0,1,2,3,4")
    args = ap.parse_args()

    hold = set()
    if HOLDOUT.is_file():
        hold = set(json.loads(HOLDOUT.read_text(encoding="utf-8"))["idxs"])
    if args.set == "hard5":
        idxs = [13541, 14613, 18665, 19426, 19431]
    elif HARD120.is_file():
        pool = json.loads(HARD120.read_text(encoding="utf-8"))["idxs"]
        if args.set == "hard30":
            idxs = pool[:30]
        elif args.set == "hard120":
            idxs = pool[:120]
        else:
            idxs = [i for i in pool if i not in hold]
    else:
        idxs = [13541, 14613, 18665, 19426, 19431]
    idxs = idxs[: int(args.n_maps)]
    regime_ids = [int(x) for x in str(args.regimes).split(",") if x.strip() != ""]
    regime_ids = [r for r in regime_ids if 0 <= r < N_REGIMES]
    base = _load_base(idxs)
    facn = str(FACN if FACN.is_file() else CKPT / "facn_k_v1.pt")
    fleet = str(FLEET if FLEET.is_file() else CKPT / "fleet_assign_v3.pt")

    OUT.mkdir(parents=True, exist_ok=True)
    print(
        f"[mode-teacher] maps={len(idxs)} regimes={regime_ids} workers={args.workers}",
        flush=True,
    )
    payloads = []
    for j, i in enumerate(idxs):
        for rid in regime_ids:
            payloads.append(
                {
                    "idx": int(i),
                    "regime_id": int(rid),
                    "facn": facn,
                    "fleet": fleet,
                    "sim": int(args.sim),
                    "wall": float(args.wall),
                    "seed": 9000 + j * 10 + rid,
                }
            )
    rows: List[dict] = []
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = [ex.submit(_run_one, p) for p in payloads]
        for fut in as_completed(futs):
            rows.append(fut.result())

    by_idx: Dict[int, List[dict]] = {}
    for r in rows:
        by_idx.setdefault(int(r["idx"]), []).append(r)

    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    kept = []
    for i, trials in by_idx.items():
        b = base.get(i) or {}
        scored = []
        for r in trials:
            if r.get("err") or not r.get("full100") or not r.get("valid"):
                continue
            scored.append((_score(r, b), r))
        if not scored:
            print(f"  SYN_{i}: no valid regime", flush=True)
            continue
        scored.sort(key=lambda x: -x[0])
        best_s, best = scored[0]
        meta = load_synth_meta(i)
        feat = mode_feat_from_meta(meta).tolist()
        bt = float(b.get("urgent_timeout_rate") or 0.0)
        to = float(best["urgent_timeout_rate"])
        to_rel = (
            0.0
            if bt <= 1e-9 and to <= 1e-9
            else ((bt - to) / bt if bt > 1e-9 else -1.0)
        )
        kept.append(
            {
                "idx": i,
                "regime_id": int(best["regime_id"]),
                "regime": best["regime"],
                "feat": feat,
                "to": to,
                "sim": best.get("sim"),
                "to_rel": round(to_rel, 4),
                "score": round(best_s, 4),
                "n_ok": len(scored),
            }
        )
        print(
            f"  SYN_{i}: best={best['regime']}(id={best['regime_id']}) "
            f"to={to:.3f} rel={to_rel:.3f} n_ok={len(scored)}",
            flush=True,
        )

    raw_path = OUT / f"teacher_raw_{args.set}.jsonl"
    with raw_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    dump_path = OUT / f"teacher_dump_{args.set}.json"
    dump_path.write_text(json.dumps(kept), encoding="utf-8")
    (OUT / "teacher_dump.json").write_text(json.dumps(kept), encoding="utf-8")
    # regime histogram
    hist = {}
    for k in kept:
        hist[k["regime"]] = hist.get(k["regime"], 0) + 1
    print(f"[mode-teacher] kept={len(kept)} hist={hist} → {dump_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
