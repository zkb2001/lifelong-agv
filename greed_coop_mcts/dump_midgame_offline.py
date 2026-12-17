"""Hard-curriculum Midgame v4 StageHorizon teacher dump.

Explore trials sample joint endpoint+wait_k; keep trials that beat trial0.
Stores grid/agent/cand/mask + labels to npz.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from greed_coop_mcts.paths import CKPT, RESULTS

OUT = RESULTS / "midgame_offline"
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
if not BASE.is_file():
    BASE = (
        Path(__file__).resolve().parents[3]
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


def _is_hard(base: Optional[dict], meta: dict, *, to_th: float, sim_th: float) -> bool:
    b = base or {}
    to = float(b.get("urgent_timeout_rate") or 0.0)
    sim = float(b.get("sim") or 0.0)
    if to >= float(to_th):
        return True
    if sim_th > 0 and sim >= float(sim_th):
        return True
    n = int(meta.get("n_agvs") or meta.get("n") or 0)
    pack = int(meta.get("n_blocked_interior") or meta.get("pack") or 0)
    return n >= 12 and pack >= 140


def _score(r: dict, base: Optional[dict]) -> float:
    to = float(r.get("urgent_timeout_rate") or 0.0)
    sim = float(r.get("sim") or 1e9)
    s = -20.0 * to - 0.001 * sim
    s += 5.0 if r.get("full100") else -20.0
    s += 2.0 if r.get("valid") else -5.0
    if base:
        bt = float(base.get("urgent_timeout_rate") or 0.0)
        bsim = float(base.get("sim") or sim)
        if bt > 1e-9:
            s += 40.0 * (bt - to) / bt
        if r.get("full100") and bsim > 0:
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
    os.environ.pop("GREED_ASSIGN_AB", None)
    os.environ.pop("GREED_MODE_CTRL", None)
    os.environ.pop("GREED_ASSIGN_EXPLORE", None)
    os.environ["GREED_FACN_CKPT"] = str(payload["facn"])
    os.environ["GREED_ASSIGN_CKPT"] = str(payload["fleet"])

    os.environ["GREED_MIDGAME_H"] = str(payload.get("horizon", 12))
    if payload.get("explore"):
        os.environ["GREED_MIDGAME"] = "1"
        os.environ["GREED_MIDGAME_RECORD"] = "1"
        os.environ["GREED_MIDGAME_DONE_FRAC"] = "0.7"
        os.environ["GREED_MIDGAME_EXPLORE"] = "1"
        os.environ["GREED_MIDGAME_TEMP"] = str(payload.get("temperature", 1.15))
        if payload.get("mid_ckpt"):
            os.environ["GREED_MIDGAME_CKPT"] = str(payload["mid_ckpt"])
        else:
            os.environ.pop("GREED_MIDGAME_CKPT", None)
    else:
        os.environ.pop("GREED_MIDGAME", None)
        os.environ.pop("GREED_MIDGAME_RECORD", None)
        os.environ.pop("GREED_MIDGAME_EXPLORE", None)
        os.environ.pop("GREED_MIDGAME_CKPT", None)

    import sys

    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)

    from greed_coop_mcts.solve import solve
    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    idx = int(payload["idx"])
    trial = int(payload.get("trial", 0))
    t0 = time.perf_counter()
    err = None
    r: Dict[str, Any] = {}
    steps_path = ""
    n_steps = 0
    max_steps = int(payload.get("max_steps", 800))
    trial_dir = Path(payload["trial_dir"])
    trial_dir.mkdir(parents=True, exist_ok=True)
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
            result_tag="mid_v4_dump",
            downgrade="stagenet",
        )
        pol = r.pop("_midgame_policy", None)
        if pol is not None and hasattr(pol, "rollout") and pol.rollout.steps:
            steps = list(pol.rollout.steps)
            pol.rollout.clear()
            # Drop steps that never got Meeting process labels.
            steps = [
                s
                for s in steps
                if int(getattr(s, "meet_endpoint_id", -1)) >= 0
            ]
            if not steps:
                raise RuntimeError("no process-labeled mid steps")
            if len(steps) > max_steps:
                rng = np.random.default_rng(idx * 1000 + trial)
                pick = rng.choice(len(steps), size=max_steps, replace=False)
                steps = [steps[int(i)] for i in sorted(pick.tolist())]
            grids = np.stack([np.asarray(s.grid, dtype=np.float16) for s in steps])
            agents = np.stack([np.asarray(s.agent, dtype=np.float32) for s in steps])
            cands = np.stack([np.asarray(s.cands, dtype=np.float32) for s in steps])
            masks = np.stack([np.asarray(s.mask, dtype=np.float32) for s in steps])
            eps = np.asarray([int(s.endpoint_id) for s in steps], dtype=np.int16)
            wks = np.asarray([int(s.wait_k_id) for s in steps], dtype=np.int16)
            meets = np.asarray([int(s.meet_endpoint_id) for s in steps], dtype=np.int16)
            meet_wks = np.asarray(
                [int(getattr(s, "meet_wait_k_id", 0)) for s in steps], dtype=np.int16
            )
            out_p = trial_dir / f"{idx}_{trial}.npz"
            np.savez_compressed(
                out_p,
                grids=grids,
                agents=agents,
                cands=cands,
                masks=masks,
                endpoints=eps,
                wait_ks=wks,
                meet_endpoints=meets,
                meet_wait_ks=meet_wks,
                arch=np.asarray(["mid_v4_stage"]),
            )
            steps_path = str(out_p)
            n_steps = int(eps.shape[0])
            del steps, grids, agents, cands, masks, eps, wks, meets, meet_wks
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    return {
        "idx": idx,
        "trial": trial,
        "explore": bool(payload.get("explore")),
        "err": err,
        "urgent_timeout_rate": float(r.get("urgent_timeout_rate") or 0.0),
        "sim": r.get("sim_time"),
        "valid": bool(r.get("validate_ok")),
        "full100": bool(done >= total and total > 0),
        "done": done,
        "total": total,
        "wall": round(time.perf_counter() - t0, 2),
        "steps_path": steps_path,
        "n_steps": n_steps,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-maps", type=int, default=24)
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--wall", type=float, default=120.0)
    ap.add_argument("--sim", type=int, default=80000)
    ap.add_argument("--temp", type=float, default=1.15)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--to-th", type=float, default=0.15)
    ap.add_argument("--sim-pctl", type=float, default=75.0)
    ap.add_argument("--max-steps", type=int, default=800)
    ap.add_argument(
        "--set", type=str, default="hard", choices=["hard5", "hard30", "hard", "hard120"]
    )
    ap.add_argument("--mid-ckpt", type=str, default="")
    ap.add_argument("--require-beat-greedy", action="store_true", default=True)
    ap.add_argument("--no-require-beat-greedy", action="store_false", dest="require_beat_greedy")
    args = ap.parse_args()

    hold = set()
    if HOLDOUT.is_file():
        hold = set(json.loads(HOLDOUT.read_text(encoding="utf-8"))["idxs"])
    hard120_path = HARD120
    if not hard120_path.is_file():
        hard120_path = (
            Path(__file__).resolve().parents[3]
            / "final_version"
            / "greed_coop_mcts"
            / "results"
            / "ablation"
            / "hard120_urgent_idxs.json"
        )
    if args.set == "hard5":
        idxs = [13541, 14613, 18665, 19426, 19431]
    elif hard120_path.is_file():
        pool = json.loads(hard120_path.read_text(encoding="utf-8"))["idxs"]
        if args.set == "hard30":
            idxs = pool[:30]
        elif args.set == "hard120":
            idxs = pool[:120]
        else:
            idxs = [i for i in pool if i not in hold]
    else:
        idxs = [13541, 14613, 18665, 19426, 19431]

    base_all = _load_base(idxs)
    sims = [
        float(base_all[i]["sim"])
        for i in idxs
        if i in base_all and base_all[i].get("sim")
    ]
    sim_th = float(np.percentile(sims, float(args.sim_pctl))) if sims else 0.0

    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    hard_idxs = []
    for i in idxs:
        try:
            meta = load_synth_meta(i)
        except Exception:  # noqa: BLE001
            meta = {}
        if _is_hard(base_all.get(i), meta, to_th=float(args.to_th), sim_th=sim_th):
            hard_idxs.append(int(i))
    hard_idxs = hard_idxs[: int(args.n_maps)]
    print(
        f"[mid-dump] v4-stage pool={len(idxs)} hard={len(hard_idxs)} "
        f"H={args.horizon} trials={args.trials} workers={args.workers}",
        flush=True,
    )
    if not hard_idxs:
        return 1

    facn = str(FACN if FACN.is_file() else CKPT / "facn_k_v1.pt")
    fleet = str(FLEET if FLEET.is_file() else CKPT / "fleet_assign_v3.pt")
    OUT.mkdir(parents=True, exist_ok=True)
    trial_dir = OUT / f"trials_v4_{args.set}"
    trial_dir.mkdir(parents=True, exist_ok=True)

    payloads = []
    for j, i in enumerate(hard_idxs):
        for t in range(int(args.trials)):
            payloads.append(
                {
                    "idx": int(i),
                    "trial": int(t),
                    "explore": t > 0,
                    "temperature": float(args.temp),
                    "horizon": int(args.horizon),
                    "facn": facn,
                    "fleet": fleet,
                    "mid_ckpt": str(args.mid_ckpt or ""),
                    "sim": int(args.sim),
                    "wall": float(args.wall),
                    "seed": 15000 + j * 100 + t,
                    "trial_dir": str(trial_dir),
                    "max_steps": int(args.max_steps),
                }
            )

    rows: List[dict] = []
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = [ex.submit(_run_one, p) for p in payloads]
        for fut in as_completed(futs):
            rows.append(fut.result())
            if len(rows) % 16 == 0:
                print(f"[mid-dump] finished {len(rows)}/{len(payloads)}", flush=True)

    by_idx: Dict[int, List[dict]] = {}
    for r in rows:
        by_idx.setdefault(int(r["idx"]), []).append(r)

    kept = []
    for i, trials in by_idx.items():
        b = base_all.get(i) or {}
        bt = float(b.get("urgent_timeout_rate") or 0.0)
        greedy = next((t for t in trials if int(t.get("trial", -1)) == 0), None)
        scored = []
        for r in trials:
            if r.get("err") or not r.get("full100") or not r.get("valid"):
                continue
            scored.append((_score(r, b), r))
        if not scored:
            print(f"  SYN_{i}: no valid dual trial", flush=True)
            continue
        scored.sort(key=lambda x: -x[0])
        best = None
        best_s = None
        g_to = (
            float(greedy["urgent_timeout_rate"])
            if greedy and greedy.get("full100") and greedy.get("valid")
            else None
        )
        g_sim = (
            float(greedy.get("sim") or 1e9)
            if greedy and greedy.get("full100")
            else None
        )
        for s, r in scored:
            if args.require_beat_greedy and g_to is not None:
                if int(r["trial"]) == 0:
                    continue
                if float(r["urgent_timeout_rate"]) > g_to + 1e-9:
                    continue
            best, best_s = r, s
            break
        if best is None:
            print(f"  SYN_{i}: no explore beat greedy", flush=True)
            continue
        to = float(best["urgent_timeout_rate"])
        to_rel = (
            0.0
            if bt <= 1e-9 and to <= 1e-9
            else ((bt - to) / bt if bt > 1e-9 else -1.0)
        )
        if g_to is not None:
            adv_to = g_to - to
            adv_sim = ((g_sim or to) - float(best.get("sim") or g_sim or 1)) / max(
                1.0, float(g_sim or 1)
            )
        else:
            adv_to = bt - to
            adv_sim = 0.0
        advantage = max(0.05, 0.6 * max(0.0, adv_to) + 0.15 * max(0.0, adv_sim) + 0.05)
        sp = str(best.get("steps_path") or "")
        n_sp = int(best.get("n_steps") or 0)
        if not sp or n_sp <= 0:
            print(f"  SYN_{i}: best has 0 mid steps", flush=True)
            continue
        kept.append(
            {
                "idx": i,
                "trial": int(best["trial"]),
                "to": to,
                "sim": best.get("sim"),
                "to_rel": round(to_rel, 4),
                "advantage": round(float(advantage), 4),
                "score": round(float(best_s or 0), 4),
                "n_steps": n_sp,
                "steps_path": sp,
                "arch": "mid_v4_stage",
            }
        )
        print(
            f"  SYN_{i}: trial={best['trial']} to={to:.3f} rel={to_rel:.3f} "
            f"steps={n_sp} adv={advantage:.3f}",
            flush=True,
        )

    raw_path = OUT / f"raw_v4_{args.set}.jsonl"
    with raw_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    dump_path = OUT / "dump_filtered.json"
    dump_path.write_text(json.dumps(kept), encoding="utf-8")
    (OUT / f"dump_filtered_v4_{args.set}.json").write_text(
        json.dumps(kept), encoding="utf-8"
    )
    print(
        f"[mid-dump] kept={len(kept)}/{len(hard_idxs)} "
        f"steps={sum(k['n_steps'] for k in kept)} → {dump_path}",
        flush=True,
    )
    return 0 if kept else 1


if __name__ == "__main__":
    raise SystemExit(main())
