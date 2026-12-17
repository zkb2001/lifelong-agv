"""Counterfactual teacher — keep only trajectories that beat rule/oracle ref.

Per map: K FleetAssign rollouts (greedy + explore). Dump steps only if
full100, R > R_ref + eps, and sim <= 1.02 * sim_ref.
Supports syn1000 idxs + resume via raw jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import torch

from greed_coop_mcts.fleet_assign_net import (
    FLEET_CKPT_V2,
    FLEET_CKPT_V3,
    load_fleet_policy,
    make_fleet_net,
    save_fleet_policy,
)
from greed_coop_mcts.paths import CKPT, RESULTS

OUT = RESULTS / "fleet_teacher"
FACN = CKPT / "facn_k_v1_2.pt"
HARD120 = Path(__file__).resolve().parent / "results" / "ablation" / "hard120_urgent_idxs.json"
SYN1000 = Path(__file__).resolve().parent / "results" / "ablation" / "syn1000_train_idxs.json"
HOLDOUT = Path(__file__).resolve().parent / "results" / "ablation" / "hard_holdout100_idxs.json"
BASE = (
    Path(__file__).resolve().parents[2]
    / "final_version"
    / "greed_coop_mcts"
    / "results"
    / "ablation"
    / "syn10k_urgent.jsonl"
)
ORACLE_H30 = (
    Path(__file__).resolve().parent
    / "results"
    / "ablation"
    / "ai_oracle_hard30.json"
)
MEET0 = CKPT / "fleet_assign_v2_meet0.pt"


def _reward(r: dict) -> float:
    to = float(r.get("urgent_timeout_rate") or 0.0)
    ot = float(r.get("urgent_avg_overtime") or 0.0)
    sim = float(r.get("sim") or r.get("sim_time") or 80000)
    valid = 1.0 if r.get("valid") or r.get("validate_ok") else -2.0
    full = 1.0 if r.get("full100") else -5.0
    return float(-6.0 * to - 0.002 * ot - 0.0012 * sim + valid + 2.0 * full)


def _run_fleet(payload: dict) -> dict:
    os.environ["PYTHONHASHSEED"] = str(int(payload.get("seed", 0)))
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_URGENT_PROMOTE"] = "1"
    os.environ["GREED_DOWNGRADE"] = "stagenet"
    os.environ["GREED_ASSIGN_RANK"] = "0"
    os.environ["GREED_PACE"] = "0"
    os.environ["GREED_PURE_MEET"] = "0"
    os.environ.pop("GREED_ASSIGN_ORACLE", None)
    os.environ.pop("GREED_ASSIGN_RL", None)
    os.environ["GREED_FACN_CKPT"] = str(payload["facn"])
    import sys

    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)

    from greed_coop_mcts.fleet_assign_net import FleetAssignPolicy, make_fleet_net
    from greed_coop_mcts.solve import solve
    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    net = make_fleet_net(payload.get("arch", "v3"))
    net.load_state_dict(payload["state_dict"], strict=False)
    pol = FleetAssignPolicy(
        net,
        device="cpu",
        temperature=float(payload.get("temperature", 1.0)),
        explore=bool(payload.get("explore", False)),
        record=True,
    )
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
            assign_policy=pol,
            result_tag="fleet_teacher",
            downgrade="stagenet",
        )
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    steps = [
        {"feats": s.feats.tolist(), "action": int(s.action), "log_prob": float(s.log_prob)}
        for s in pol.rollout.steps
    ]
    return {
        "idx": idx,
        "trial": int(payload.get("trial", 0)),
        "kind": "fleet",
        "err": err,
        "urgent_timeout_rate": float(r.get("urgent_timeout_rate") or 0.0),
        "urgent_avg_overtime": float(r.get("urgent_avg_overtime") or 0.0),
        "sim": r.get("sim_time"),
        "valid": bool(r.get("validate_ok")),
        "full100": bool(done >= total and total > 0),
        "done": done,
        "total": total,
        "wall": round(time.perf_counter() - t0, 2),
        "steps": steps,
        "n_steps": len(steps),
    }


def _load_idxs(args: argparse.Namespace) -> List[int]:
    if args.idxs_file:
        blob = json.loads(Path(args.idxs_file).read_text(encoding="utf-8"))
        return [int(i) for i in blob["idxs"][: int(args.n_maps)]]
    if args.set == "syn1000" and SYN1000.is_file():
        blob = json.loads(SYN1000.read_text(encoding="utf-8"))
        return [int(i) for i in blob["idxs"][: int(args.n_maps)]]
    if HARD120.is_file():
        return json.loads(HARD120.read_text(encoding="utf-8"))["idxs"][: int(args.n_maps)]
    return [13541, 14613, 18665, 19426, 19431]


def _filter_dumps(
    results: List[dict],
    orc_ref: Dict[int, dict],
    base: Dict[int, dict],
    eps: float,
    sim_ratio: float,
    *,
    require_to_improve: bool = False,
    to_ratio: float = 0.9,
) -> Tuple[List[dict], int]:
    by_idx: Dict[int, List[dict]] = {}
    for r in results:
        by_idx.setdefault(int(r["idx"]), []).append(r)

    dumps = []
    n_reject = 0
    for i, trials in by_idx.items():
        orc = orc_ref.get(i) or base.get(i) or {}
        to_orc = float(orc.get("urgent_timeout_rate") or orc.get("timeout_rate") or 0)
        r_orc = _reward(
            {
                "urgent_timeout_rate": to_orc,
                "urgent_avg_overtime": float(
                    orc.get("urgent_avg_overtime") or orc.get("overtime") or 0
                ),
                "sim": orc.get("sim") or orc.get("avg_sim"),
                "valid": True,
                "full100": bool(orc.get("full100", True)),
            }
        )
        sim_orc = float(orc.get("sim") or orc.get("avg_sim") or 1e9)
        scored = []
        for r in trials:
            if r.get("err") or not r.get("full100") or not r.get("valid"):
                continue
            rr = {
                "urgent_timeout_rate": r["urgent_timeout_rate"],
                "urgent_avg_overtime": r["urgent_avg_overtime"],
                "sim": r.get("sim"),
                "valid": r.get("valid"),
                "full100": r.get("full100"),
            }
            scored.append((_reward(rr), r))
        if not scored:
            n_reject += 1
            continue
        scored.sort(key=lambda x: -x[0])
        best_R, best = scored[0]
        sim_b = float(best.get("sim") or 1e9)
        to_b = float(best["urgent_timeout_rate"])
        to_ok = True
        if require_to_improve:
            # Need clear timeout cut vs ref (or absolute when ref~0).
            if to_orc > 1e-9:
                to_ok = to_b <= to_orc * float(to_ratio) + 1e-12
            else:
                to_ok = to_b <= to_orc + 1e-12
        if (
            best_R < r_orc + float(eps)
            or sim_b > sim_orc * float(sim_ratio)
            or not to_ok
        ):
            n_reject += 1
            print(
                f"[reject] SYN_{i} R={best_R:.3f} Rorc={r_orc:.3f} "
                f"to={to_b:.3f}/{to_orc:.3f} sim={sim_b:.0f}/{sim_orc:.0f}",
                flush=True,
            )
            continue
        dumps.append(
            {
                "idx": i,
                "score": best_R,
                "score_orc": r_orc,
                "trial": best["trial"],
                "urgent_timeout_rate": best["urgent_timeout_rate"],
                "sim": best.get("sim"),
                "steps": best.get("steps") or [],
                "regime": (base.get(i) or {}).get("regime"),
            }
        )
        print(
            f"[keep] SYN_{i} trial={best['trial']} R={best_R:.3f}>{r_orc:.3f} "
            f"to={best['urgent_timeout_rate']:.3f} sim={best.get('sim')}",
            flush=True,
        )
    return dumps, n_reject


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-maps", type=int, default=1000)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sim", type=int, default=80000)
    ap.add_argument("--wall", type=float, default=140.0)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--sim-ratio", type=float, default=1.02)
    ap.add_argument(
        "--set",
        type=str,
        default="syn1000",
        choices=["hard30", "hard120", "syn1000", "hard_dual"],
    )
    ap.add_argument("--idxs-file", type=str, default="")
    ap.add_argument("--init", type=str, default="")
    ap.add_argument("--arch", type=str, default="v3")
    ap.add_argument("--out-dump", type=str, default="")
    ap.add_argument("--raw-jsonl", type=str, default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--require-to-improve", action="store_true")
    ap.add_argument("--to-ratio", type=float, default=0.9)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    raw_path = Path(args.raw_jsonl) if args.raw_jsonl else OUT / f"teacher_raw_{args.set}.jsonl"
    dump_path = (
        Path(args.out_dump)
        if args.out_dump
        else OUT / f"teacher_dump_filtered_{args.set}.json"
    )

    init = Path(args.init) if args.init else (
        FLEET_CKPT_V3 if FLEET_CKPT_V3.is_file() else (MEET0 if MEET0.is_file() else FLEET_CKPT_V2)
    )
    net = load_fleet_policy(init) if init.is_file() else None
    if net is None:
        net = make_fleet_net(args.arch)
        print(f"[fleet-teacher] cold {args.arch}", flush=True)
    else:
        print(f"[fleet-teacher] init {init} arch={getattr(net, 'arch', '?')}", flush=True)
    arch = str(getattr(net, "arch", args.arch))
    sd = {k: v.cpu() for k, v in net.state_dict().items()}

    if args.set == "hard30":
        idxs = _load_idxs(argparse.Namespace(idxs_file=args.idxs_file, set="hard120", n_maps=30))
    elif args.set == "hard120":
        idxs = _load_idxs(argparse.Namespace(idxs_file=args.idxs_file, set="hard120", n_maps=120))
    elif args.set == "hard_dual":
        # Hard all from syn1000 + mid with high timeout; exclude holdout.
        hold = set()
        if HOLDOUT.is_file():
            hold = set(json.loads(HOLDOUT.read_text(encoding="utf-8"))["idxs"])
        syn = json.loads(SYN1000.read_text(encoding="utf-8"))["idxs"] if SYN1000.is_file() else []
        # Need regimes from BASE later — provisional list filled after base load.
        idxs = [i for i in syn if i not in hold][: int(args.n_maps)]
    else:
        idxs = _load_idxs(args)

    orc_ref: Dict[int, dict] = {}
    if ORACLE_H30.is_file():
        blob = json.loads(ORACLE_H30.read_text(encoding="utf-8"))
        for r in blob.get("rows") or []:
            orc_ref[int(r["idx"])] = r

    base: Dict[int, dict] = {}
    if BASE.is_file():
        # For hard_dual, scan enough of BASE to build pool.
        want = set(idxs) if args.set != "hard_dual" else None
        with BASE.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                i = int(rec.get("idx") or -1)
                if want is None or i in want:
                    base[i] = rec
    if args.set == "hard_dual":
        hold = set()
        if HOLDOUT.is_file():
            hold = set(json.loads(HOLDOUT.read_text(encoding="utf-8"))["idxs"])
        syn = set(json.loads(SYN1000.read_text(encoding="utf-8"))["idxs"]) if SYN1000.is_file() else set()
        hard = [
            i
            for i, rec in base.items()
            if i in syn and i not in hold and rec.get("regime") == "hard"
        ]
        mid_hi = sorted(
            [
                i
                for i, rec in base.items()
                if i in syn
                and i not in hold
                and rec.get("regime") == "mid"
                and float(rec.get("urgent_timeout_rate") or 0) >= 0.05
            ],
            key=lambda i: -float(base[i].get("urgent_timeout_rate") or 0),
        )
        idxs = hard + mid_hi
        idxs = idxs[: int(args.n_maps)]
        base = {i: base[i] for i in idxs if i in base}
        print(
            f"[fleet-teacher] hard_dual pool hard={len(hard)} mid_hi={len(mid_hi)} "
            f"use={len(idxs)}",
            flush=True,
        )

    done_keys: Set[Tuple[int, int]] = set()
    prior: List[dict] = []
    if args.resume and raw_path.is_file():
        with raw_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                # drop bulky steps from memory filter pass later — keep all for filter
                prior.append(r)
                done_keys.add((int(r["idx"]), int(r["trial"])))
        print(f"[fleet-teacher] resume {len(done_keys)} raw rows from {raw_path}", flush=True)

    facn = str(FACN if FACN.is_file() else CKPT / "facn_k_v1.pt")
    payloads = []
    for i in idxs:
        for t in range(int(args.trials)):
            if (i, t) in done_keys:
                continue
            payloads.append(
                {
                    "idx": i,
                    "trial": t,
                    "state_dict": sd,
                    "arch": arch,
                    "facn": facn,
                    "sim": args.sim,
                    "wall": args.wall,
                    "temperature": 1.0 if t == 0 else 0.75 + 0.25 * t,
                    "explore": t > 0,
                    "seed": i * 100 + t,
                }
            )

    print(
        f"[fleet-teacher] set={args.set} maps={len(idxs)} trials={args.trials} "
        f"todo={len(payloads)} workers={args.workers} out={dump_path}",
        flush=True,
    )

    results: List[dict] = list(prior)
    if payloads:
        with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            futs = {ex.submit(_run_fleet, p): p for p in payloads}
            with raw_path.open("a", encoding="utf-8") as raw_f:
                for fut in as_completed(futs):
                    r = fut.result()
                    results.append(r)
                    # Compact resume row — steps stay in-memory for this session only.
                    slim = {k: v for k, v in r.items() if k != "steps"}
                    raw_f.write(json.dumps(slim) + "\n")
                    raw_f.flush()
                    print(
                        f"  SYN_{r['idx']} t{r['trial']}: to={r['urgent_timeout_rate']:.3f} "
                        f"sim={r.get('sim')} full={r.get('full100')} steps={r['n_steps']} "
                        f"wall={r['wall']}s"
                        + (f" ERR={r['err']}" if r.get("err") else ""),
                        flush=True,
                    )

    req_to = bool(args.require_to_improve) or args.set == "hard_dual"
    dumps, n_reject = _filter_dumps(
        results,
        orc_ref,
        base,
        float(args.eps),
        float(args.sim_ratio),
        require_to_improve=req_to,
        to_ratio=float(args.to_ratio),
    )
    # Re-record any kept winners that were resumed without steps.
    need_rec = [d for d in dumps if not d.get("steps")]
    if need_rec:
        print(f"[fleet-teacher] re-record steps for {len(need_rec)} kept maps", flush=True)
        rec_payloads = []
        for d in need_rec:
            t = int(d["trial"])
            rec_payloads.append(
                {
                    "idx": int(d["idx"]),
                    "trial": t,
                    "state_dict": sd,
                    "arch": arch,
                    "facn": facn,
                    "sim": args.sim,
                    "wall": args.wall,
                    "temperature": 1.0 if t == 0 else 0.75 + 0.25 * t,
                    "explore": t > 0,
                    "seed": int(d["idx"]) * 100 + t,
                }
            )
        by_key = {}
        with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            futs = {ex.submit(_run_fleet, p): p for p in rec_payloads}
            for fut in as_completed(futs):
                r = fut.result()
                by_key[(int(r["idx"]), int(r["trial"]))] = r.get("steps") or []
        for d in dumps:
            if not d.get("steps"):
                d["steps"] = by_key.get((int(d["idx"]), int(d["trial"]))) or []

    dump_path.write_text(json.dumps(dumps, indent=2), encoding="utf-8")
    # Also refresh the short-name alias used by older BC defaults.
    alias = OUT / "teacher_dump_filtered.json"
    alias.write_text(json.dumps(dumps, indent=2), encoding="utf-8")
    n_steps = sum(len(d["steps"]) for d in dumps)
    print(
        f"[fleet-teacher] wrote {dump_path} keep={len(dumps)} reject~{n_reject} "
        f"steps={n_steps} raw={raw_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
