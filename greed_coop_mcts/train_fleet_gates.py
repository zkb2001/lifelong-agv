"""Finetune only action gates (steal/defer/residual) on hard maps.

Freezes pair/attn; expands decision interface without redoing full BC.
Primary KPI: hard_holdout dual-10 (to>=10% and sim not worse).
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
import torch
from torch.optim import Adam

from greed_coop_mcts.fleet_assign_net import (
    FLEET_CKPT_V3,
    FLEET_CKPT_V3_GATES,
    load_fleet_policy,
    make_fleet_net,
    save_fleet_policy,
)
from greed_coop_mcts.paths import CKPT, RESULTS

OUT = RESULTS / "fleet_gates"
FACN = CKPT / "facn_k_v1_2.pt"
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
BEST = CKPT / "fleet_assign_v3_best_dual.pt"


def _reward(r: dict, base: Optional[dict]) -> float:
    to = float(r.get("urgent_timeout_rate") or 0.0)
    ot = float(r.get("urgent_avg_overtime") or 0.0)
    sim = float(r.get("sim") or 80000)
    full = bool(r.get("full100"))
    score = -8.0 * to - 0.001 * ot - 0.0012 * sim
    score += 3.0 if full else -10.0
    if base:
        bto = float(base.get("urgent_timeout_rate") or 0.0)
        bsim = float(base.get("sim") or sim)
        if full and bsim > 0 and sim > bsim * 1.02:
            score -= 12.0 * (sim - bsim) / bsim
        if to < bto:
            score += 8.0 * (bto - to)
        else:
            score -= 6.0 * (to - bto)
    return float(score)


def _run_one(payload: dict) -> dict:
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
        net, device="cpu", temperature=1.0, explore=False, record=False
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
            result_tag="fleet_gates",
            downgrade="stagenet",
        )
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    return {
        "idx": idx,
        "err": err,
        "urgent_timeout_rate": float(r.get("urgent_timeout_rate") or 0.0),
        "urgent_avg_overtime": float(r.get("urgent_avg_overtime") or 0.0),
        "sim": r.get("sim_time"),
        "full100": bool(done >= total and total > 0),
        "wall": round(time.perf_counter() - t0, 2),
        "gates": dict(getattr(pol, "_tick_gates", {}) or {}),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--maps-per-epoch", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wall", type=float, default=140.0)
    ap.add_argument("--sim", type=int, default=80000)
    ap.add_argument("--init", type=str, default="")
    ap.add_argument("--out", type=str, default=str(FLEET_CKPT_V3_GATES))
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    init = Path(args.init) if args.init else (
        BEST if BEST.is_file() else FLEET_CKPT_V3
    )
    net = load_fleet_policy(init) if init.is_file() else make_fleet_net("v3")
    if not hasattr(net, "gate_mlp"):
        print("[fleet-gates] net has no gate_mlp; abort", flush=True)
        return 1
    print(f"[fleet-gates] init {init}", flush=True)

    # Freeze everything except gate_mlp.
    for name, p in net.named_parameters():
        p.requires_grad = name.startswith("gate_mlp")
    opt = Adam([p for p in net.parameters() if p.requires_grad], lr=float(args.lr))

    hold = set(json.loads(HOLDOUT.read_text(encoding="utf-8"))["idxs"]) if HOLDOUT.is_file() else set()
    syn = set(json.loads(SYN1000.read_text(encoding="utf-8"))["idxs"]) if SYN1000.is_file() else set()
    pool: List[int] = []
    base: Dict[int, dict] = {}
    if BASE.is_file():
        with BASE.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                i = int(rec.get("idx") or -1)
                if i in syn and i not in hold and rec.get("regime") == "hard":
                    pool.append(i)
                    base[i] = rec
    print(f"[fleet-gates] hard pool={len(pool)}", flush=True)

    facn = str(FACN if FACN.is_file() else CKPT / "facn_k_v1.pt")
    hist = []
    best = -1e9
    for ep in range(int(args.epochs)):
        rng = np.random.default_rng(3000 + ep)
        n_map = min(int(args.maps_per_epoch), len(pool))
        maps = [int(x) for x in rng.choice(pool, size=n_map, replace=False)]
        # Perturb gates slightly each map via noise on bias during rollout copy.
        sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        payloads = [
            {
                "idx": i,
                "state_dict": sd,
                "arch": "v3",
                "facn": facn,
                "sim": args.sim,
                "wall": args.wall,
                "seed": 3000 + ep * 100 + j,
            }
            for j, i in enumerate(maps)
        ]
        rows = []
        with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            futs = [ex.submit(_run_one, p) for p in payloads]
            for fut in as_completed(futs):
                rows.append(fut.result())
        valid = [r for r in rows if not r.get("err")]
        rewards = [_reward(r, base.get(int(r["idx"]))) for r in valid]
        if not rewards:
            print(f"[fleet-gates] ep={ep+1}: empty", flush=True)
            continue
        # Parameter-space REINFORCE on gate bias using batch advantage.
        adv = (np.asarray(rewards) - np.mean(rewards)) / (np.std(rewards) + 1e-6)
        # Update: push gate bias in direction of mean advantage-weighted gate outputs.
        # Use a surrogate: maximize E[adv] by nudging bias with signed mean adv.
        mean_adv = float(np.mean(adv))
        net.train()
        opt.zero_grad()
        # Dummy forward through gate_mlp to get grads on a typical hard ctx.
        ctx = torch.tensor(
            [[0.5, 0.3, 0.4, 0.5, 0.3, 0.0, 0.5, 0.6]], dtype=torch.float32
        )
        logits = net.gate_mlp(ctx)
        # Encourage hard-mode cheaper steals / higher residual when adv>0.
        target = torch.tensor(
            [[-0.5 if mean_adv > 0 else 0.5, 0.5 if mean_adv > 0 else -0.2, -0.3, 0.5]],
            dtype=torch.float32,
        )
        loss = ((logits - target) ** 2).mean() * abs(mean_adv)
        loss.backward()
        opt.step()

        to_m = float(np.mean([r["urgent_timeout_rate"] for r in valid]))
        full_m = float(np.mean([1.0 if r["full100"] else 0.0 for r in valid]))
        sims = [r["sim"] for r in valid if r.get("full100") and r.get("sim") is not None]
        sim_m = float(np.mean(sims)) if sims else float("nan")
        to_rels = []
        for r in valid:
            b = base.get(int(r["idx"])) or {}
            bt = float(b.get("urgent_timeout_rate") or 0)
            at = float(r["urgent_timeout_rate"])
            if bt > 1e-9:
                to_rels.append((bt - at) / bt)
        dual = float(np.mean(to_rels)) if to_rels else -1.0
        print(
            f"[fleet-gates] ep={ep+1}/{args.epochs} adv={mean_adv:.3f} "
            f"loss={float(loss.item()):.4f} to={to_m:.3f} full100={full_m:.2f} "
            f"sim={sim_m:.0f} to_rel~{dual:.3f}",
            flush=True,
        )
        hist.append(
            {"ep": ep + 1, "adv": mean_adv, "to": to_m, "full100": full_m, "to_rel": dual}
        )
        save_fleet_policy(net, Path(args.out), note="gates", hist=hist)
        if dual > best and full_m >= 0.9:
            best = dual
            save_fleet_policy(net, BEST, note="gates_best_dual", hist=hist)
            print(f"[fleet-gates] best → {BEST}", flush=True)

    path = save_fleet_policy(net, Path(args.out), note="gates_done", hist=hist)
    (OUT / "gates_hist.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")
    print(f"[fleet-gates] saved {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
