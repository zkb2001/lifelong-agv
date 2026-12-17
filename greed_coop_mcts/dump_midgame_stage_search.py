"""Dump StageHorizon teachers from sequential Meeting stage-search (H max)."""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def _run_meeting_baseline(payload: dict) -> dict:
    """Trial0: Meeting-only (no stage search) for beat check. Module-level for Windows pickling."""
    import sys

    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    from greed_coop_mcts.solve import solve
    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    os.environ["PYTHONHASHSEED"] = str(int(payload.get("seed", 0)))
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_URGENT_PROMOTE"] = "1"
    os.environ["GREED_DOWNGRADE"] = "stagenet"
    os.environ["GREED_ASSIGN_RANK"] = "0"
    os.environ["GREED_PACE"] = "0"
    os.environ["GREED_ASSIGN_PURE"] = "1"
    os.environ["GREED_PURE_CTRL"] = "1"
    os.environ["GREED_FACN_CKPT"] = str(payload["facn"])
    os.environ["GREED_ASSIGN_CKPT"] = str(payload["fleet"])
    os.environ.pop("GREED_MIDGAME_STAGE_SEARCH", None)
    os.environ.pop("GREED_MIDGAME", None)
    t0 = time.perf_counter()
    err = None
    r: Dict[str, Any] = {}
    try:
        meta = load_synth_meta(int(payload["idx"]))
        r = solve(
            int(payload["idx"]),
            meta=meta,
            policy="rrsc",
            device="cpu",
            wall_timeout=float(payload["wall"]),
            max_sim_time=int(payload["sim"]),
            use_facn=True,
            use_serial=True,
            use_ai_assign=True,
            result_tag="mid_stage_t0",
            downgrade="stagenet",
        )
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    return {
        "idx": int(payload["idx"]),
        "trial": 0,
        "err": err,
        "urgent_timeout_rate": float(r.get("urgent_timeout_rate") or 0.0),
        "sim": r.get("sim_time"),
        "valid": bool(r.get("validate_ok")),
        "full100": bool(done >= total and total > 0),
        "done": done,
        "total": total,
        "wall": round(time.perf_counter() - t0, 2),
        "steps_path": "",
        "n_steps": 0,
    }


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
    os.environ["GREED_FACN_CKPT"] = str(payload["facn"])
    os.environ["GREED_ASSIGN_CKPT"] = str(payload["fleet"])
    os.environ["GREED_MIDGAME"] = "1"
    os.environ["GREED_MIDGAME_RECORD"] = "1"
    os.environ["GREED_MIDGAME_DONE_FRAC"] = "0.7"
    os.environ["GREED_MIDGAME_TEMP"] = str(payload.get("temperature", 1.25))
    os.environ["GREED_MIDGAME_STAGE_SEARCH"] = "1"
    os.environ["GREED_MIDGAME_STAGE_K"] = str(payload.get("k", 8))
    if payload.get("mid_ckpt"):
        os.environ["GREED_MIDGAME_CKPT"] = str(payload["mid_ckpt"])
    # Explore off — stage search samples internally.
    os.environ.pop("GREED_MIDGAME_EXPLORE", None)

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
            result_tag="mid_stage_search",
            downgrade="stagenet",
        )
        pol = r.pop("_midgame_policy", None)
        if pol is not None and hasattr(pol, "rollout") and pol.rollout.steps:
            steps = [
                s
                for s in pol.rollout.steps
                if int(getattr(s, "meet_endpoint_id", -1)) >= 0
            ]
            pol.rollout.clear()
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
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    return {
        "idx": idx,
        "trial": trial,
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


def _run(payload: dict) -> dict:
    """ProcessPool entrypoint (must be top-level on Windows)."""
    if not payload.get("use_search", True):
        return _run_meeting_baseline(payload)
    return _run_one(payload)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-maps", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--wall", type=float, default=300.0)
    ap.add_argument("--sim", type=int, default=80000)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temp", type=float, default=1.25)
    ap.add_argument("--max-steps", type=int, default=800)
    ap.add_argument(
        "--search-trials",
        type=int,
        default=2,
        help="stage-search seeds per map; keep best vs Meeting",
    )
    ap.add_argument("--set", type=str, default="hard5", choices=["hard5", "hard30", "hard"])
    ap.add_argument("--mid-ckpt", type=str, default="")
    args = ap.parse_args()

    if args.set == "hard5":
        idxs = [13541, 14613, 18665, 19426, 19431]
    else:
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
        pool = (
            json.loads(hard120_path.read_text(encoding="utf-8"))["idxs"]
            if hard120_path.is_file()
            else [13541, 14613, 18665, 19426, 19431]
        )
        if args.set == "hard30":
            idxs = pool[:30]
        else:
            idxs = [i for i in pool if i not in hold][: int(args.n_maps)]
    idxs = idxs[: int(args.n_maps)]
    base_all = _load_base(idxs)
    n_search = max(1, int(args.search_trials))
    print(
        f"[stage-dump] maps={len(idxs)} K={args.k} search_trials={n_search} "
        f"workers={args.workers}",
        flush=True,
    )

    facn = str(FACN if FACN.is_file() else CKPT / "facn_k_v1.pt")
    fleet = str(FLEET if FLEET.is_file() else CKPT / "fleet_assign_v3.pt")
    OUT.mkdir(parents=True, exist_ok=True)
    trial_dir = OUT / f"trials_stage_{args.set}"
    trial_dir.mkdir(parents=True, exist_ok=True)

    # trial0 = Meeting-only; trials 1..N = stage-search seeds
    payloads = []
    for j, i in enumerate(idxs):
        payloads.append(
            {
                "idx": int(i),
                "trial": 0,
                "use_search": False,
                "k": int(args.k),
                "temperature": float(args.temp),
                "facn": facn,
                "fleet": fleet,
                "mid_ckpt": str(args.mid_ckpt or ""),
                "sim": int(args.sim),
                "wall": float(args.wall),
                "seed": 16000 + j * 100,
                "trial_dir": str(trial_dir),
                "max_steps": int(args.max_steps),
            }
        )
        for st in range(1, n_search + 1):
            payloads.append(
                {
                    "idx": int(i),
                    "trial": int(st),
                    "use_search": True,
                    "k": int(args.k),
                    "temperature": float(args.temp),
                    "facn": facn,
                    "fleet": fleet,
                    "mid_ckpt": str(args.mid_ckpt or ""),
                    "sim": int(args.sim),
                    "wall": float(args.wall),
                    "seed": 17000 + j * 100 + st * 17,
                    "trial_dir": str(trial_dir),
                    "max_steps": int(args.max_steps),
                }
            )

    rows: List[dict] = []
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = [ex.submit(_run, p) for p in payloads]
        for fut in as_completed(futs):
            rows.append(fut.result())
            if len(rows) % 4 == 0:
                print(f"[stage-dump] finished {len(rows)}/{len(payloads)}", flush=True)

    by_idx: Dict[int, List[dict]] = {}
    for r in rows:
        by_idx.setdefault(int(r["idx"]), []).append(r)

    kept = []
    for i, trials in by_idx.items():
        b = base_all.get(i) or {}
        bt = float(b.get("urgent_timeout_rate") or 0.0)
        greedy = next((t for t in trials if int(t.get("trial", -1)) == 0), None)
        g_to = (
            float(greedy["urgent_timeout_rate"])
            if greedy and greedy.get("full100") and greedy.get("valid")
            else None
        )
        candidates = [
            t
            for t in trials
            if int(t.get("trial", -1)) >= 1
            and not t.get("err")
            and t.get("full100")
            and t.get("valid")
            and int(t.get("n_steps") or 0) > 0
        ]
        if not candidates:
            print(f"  SYN_{i}: search invalid / no steps", flush=True)
            continue
        # Prefer beat/tie Meeting, then lower timeout, then higher score.
        def _rank(t: dict) -> Tuple[int, float, float]:
            to = float(t["urgent_timeout_rate"])
            beat = 0 if (g_to is None or to <= g_to + 1e-9) else 1
            return (beat, to, -_score(t, b))

        candidates.sort(key=_rank)
        search = candidates[0]
        to = float(search["urgent_timeout_rate"])
        if g_to is not None and to > g_to + 1e-9:
            print(
                f"  SYN_{i}: all search worse than Meeting "
                f"best_to={to:.3f}>{g_to:.3f}",
                flush=True,
            )
            continue
        to_rel = (
            0.0
            if bt <= 1e-9 and to <= 1e-9
            else ((bt - to) / bt if bt > 1e-9 else -1.0)
        )
        # Prefer dual≥0; else keep if beat Meeting.
        if to_rel < -1e-9 and g_to is not None and to >= g_to - 1e-9:
            print(f"  SYN_{i}: no dual/meeting lift to_rel={to_rel:.3f}", flush=True)
            continue
        adv_to = (g_to - to) if g_to is not None else max(0.0, to_rel)
        advantage = max(0.05, 0.6 * max(0.0, adv_to) + 0.05)
        kept.append(
            {
                "idx": i,
                "trial": int(search["trial"]),
                "to": to,
                "sim": search.get("sim"),
                "to_rel": round(to_rel, 4),
                "advantage": round(float(advantage), 4),
                "score": round(_score(search, b), 4),
                "n_steps": int(search["n_steps"]),
                "steps_path": search["steps_path"],
                "arch": "mid_v4_stage",
            }
        )
        print(
            f"  SYN_{i}: to={to:.3f} rel={to_rel:.3f} "
            f"steps={search['n_steps']} trial={search['trial']}",
            flush=True,
        )

    dump_path = OUT / "dump_filtered.json"
    dump_path.write_text(json.dumps(kept), encoding="utf-8")
    (OUT / f"dump_filtered_stage_{args.set}.json").write_text(
        json.dumps(kept), encoding="utf-8"
    )
    with (OUT / f"raw_stage_{args.set}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(
        f"[stage-dump] kept={len(kept)}/{len(idxs)} "
        f"steps={sum(k['n_steps'] for k in kept)} → {dump_path}",
        flush=True,
    )
    return 0 if kept else 1


if __name__ == "__main__":
    raise SystemExit(main())
