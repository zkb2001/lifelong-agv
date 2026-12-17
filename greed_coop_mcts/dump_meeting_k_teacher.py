"""Dump Meeting-K oracle teachers on lifelong random streams (100 maps)."""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from greed_coop_mcts.paths import CKPT, RESULTS

OUT = RESULTS / "meeting_k_offline"
FACN = CKPT / "facn_k_v1_2.pt"
FLEET = CKPT / "fleet_assign_v3_best_dual.pt"
SYN1000 = RESULTS / "ablation" / "syn1000_train_idxs.json"
HOLDOUT = RESULTS / "ablation" / "hard_holdout100_idxs.json"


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
    os.environ.setdefault("GREED_PURE_MO_AMP", "1.0")
    os.environ["GREED_PURE_MEET"] = "0"
    os.environ["GREED_FACN_CKPT"] = str(payload["facn"])
    os.environ["GREED_ASSIGN_CKPT"] = str(payload["fleet"])
    # Natural pack: no GREED_PACK_K_CAP.
    # hard5 exploration: fixed Meeting K=5 hits dual20; free short-window
    # search did not. Record that teacher (LO=HI=5) for BC.
    os.environ.pop("GREED_PACK_K_CAP", None)
    os.environ["GREED_FACN_MEET_K"] = "1"
    os.environ["GREED_FACN_MEET_K_SEARCH"] = "1"
    os.environ["GREED_FACN_MEET_K_LO"] = "5"
    os.environ["GREED_FACN_MEET_K_HI"] = "5"
    os.environ["GREED_FACN_RECORD"] = "1"
    os.environ.pop("GREED_FACN_EXPLORE", None)
    os.environ.pop("GREED_MIDGAME", None)
    os.environ.pop("GREED_MIDGAME_STAGE_SEARCH", None)

    import sys

    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)

    from greed_coop_mcts.solve import solve
    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    idx = int(payload["idx"])
    t0 = time.perf_counter()
    err = None
    r: Dict[str, Any] = {}
    n_lab = 0
    steps_path = ""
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
            result_tag="meet_k_teacher",
            downgrade="stagenet",
            lifelong_random=True,
            lifelong_seed=int(payload.get("seed", 0)),
            lifelong_batch=int(payload.get("life_batch", 24)),
            lifelong_low_water=int(payload.get("life_low", 8)),
            lifelong_max_total=int(payload.get("life_max", 100)),
        )
        facn = r.pop("_facn_ctrl", None)
        if facn is not None and getattr(facn, "rollout", None):
            steps = list(facn.rollout)
            if steps:
                feats = np.stack([s.feats.astype(np.float32) for s in steps])
                ks = np.asarray([int(s.action) for s in steps], dtype=np.int16)
                out_p = Path(payload["trial_dir"]) / f"{idx}.npz"
                out_p.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    out_p,
                    feats=feats,
                    k_class=ks,
                    idx=np.asarray([idx]),
                )
                steps_path = str(out_p)
                n_lab = int(ks.shape[0])
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 0)
    return {
        "idx": idx,
        "err": err,
        "done": done,
        "total": total,
        "sim": r.get("sim_time"),
        "valid": bool(r.get("validate_ok")),
        "urgent_timeout_rate": float(r.get("urgent_timeout_rate") or 0.0),
        "n_labels": n_lab,
        "steps_path": steps_path,
        "wall": round(time.perf_counter() - t0, 2),
        "n_facn_updates": int(r.get("n_facn_updates") or 0),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-maps", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--wall", type=float, default=240.0)
    ap.add_argument("--sim", type=int, default=80000)
    ap.add_argument("--life-max", type=int, default=100)
    ap.add_argument("--life-batch", type=int, default=24)
    ap.add_argument("--life-low", type=int, default=8)
    args = ap.parse_args()

    hold = set()
    if HOLDOUT.is_file():
        hold = set(json.loads(HOLDOUT.read_text(encoding="utf-8"))["idxs"])
    if SYN1000.is_file():
        pool = [
            int(i)
            for i in json.loads(SYN1000.read_text(encoding="utf-8"))["idxs"]
            if int(i) not in hold
        ]
    else:
        pool = list(range(10001, 10101))
    idxs = pool[: int(args.n_maps)]
    OUT.mkdir(parents=True, exist_ok=True)
    trial_dir = OUT / "trials_life100"
    trial_dir.mkdir(parents=True, exist_ok=True)

    facn = str(FACN if FACN.is_file() else CKPT / "facn_k_v1.pt")
    fleet = str(
        FLEET
        if FLEET.is_file()
        else CKPT / "fleet_assign_v3.pt"
    )
    print(
        f"[meet-k-dump] maps={len(idxs)} lifelong_max={args.life_max} "
        f"workers={args.workers}",
        flush=True,
    )
    payloads = [
        {
            "idx": int(i),
            "seed": 42000 + j,
            "facn": facn,
            "fleet": fleet,
            "wall": float(args.wall),
            "sim": int(args.sim),
            "life_max": int(args.life_max),
            "life_batch": int(args.life_batch),
            "life_low": int(args.life_low),
            "trial_dir": str(trial_dir),
        }
        for j, i in enumerate(idxs)
    ]
    rows: List[dict] = []
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = [ex.submit(_run_one, p) for p in payloads]
        for fut in as_completed(futs):
            rows.append(fut.result())
            if len(rows) % 10 == 0:
                print(f"[meet-k-dump] {len(rows)}/{len(payloads)}", flush=True)

    kept = [r for r in rows if not r.get("err") and int(r.get("n_labels") or 0) > 0]
    dump = [
        {
            "idx": r["idx"],
            "n_labels": r["n_labels"],
            "steps_path": r["steps_path"],
            "to": r["urgent_timeout_rate"],
            "sim": r.get("sim"),
            "done": r.get("done"),
            "total": r.get("total"),
        }
        for r in kept
    ]
    (OUT / "dump_meeting_k.json").write_text(json.dumps(dump), encoding="utf-8")
    with (OUT / "raw_meeting_k.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(
        f"[meet-k-dump] kept={len(kept)}/{len(idxs)} "
        f"labels={sum(d['n_labels'] for d in dump)} → {OUT / 'dump_meeting_k.json'}",
        flush=True,
    )
    return 0 if kept else 1


if __name__ == "__main__":
    raise SystemExit(main())
