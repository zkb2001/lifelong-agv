"""Step 3b: constrained PPO — only residual in feasible band; heavy full100/sim penalties."""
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
import torch.nn.functional as F
from torch.optim import Adam

from greed_coop_mcts.fleet_assign_net import (
    FLEET_CKPT_V2,
    FLEET_CKPT_V3,
    load_fleet_policy,
    make_fleet_net,
    save_fleet_policy,
)
from greed_coop_mcts.paths import CKPT, RESULTS

OUT = RESULTS / "fleet_ppo"
FACN = CKPT / "facn_k_v1_2.pt"
HARD120 = Path(__file__).resolve().parent / "results" / "ablation" / "hard120_urgent_idxs.json"
SYN1000 = Path(__file__).resolve().parent / "results" / "ablation" / "syn1000_train_idxs.json"
HOLDOUT = Path(__file__).resolve().parent / "results" / "ablation" / "hard_holdout100_idxs.json"
REG = Path(__file__).resolve().parent / "results" / "ablation" / "pure_regression_idxs.json"
BEST_DUAL = CKPT / "fleet_assign_v3_best_dual.pt"


def _ppo_scores(net, feats: torch.Tensor) -> torch.Tensor:
    try:
        return net.score_pairs(feats, residual_scale=1.0)
    except TypeError:
        return net.score_pairs(feats)
BASE = (
    Path(__file__).resolve().parents[2]
    / "final_version"
    / "greed_coop_mcts"
    / "results"
    / "ablation"
    / "syn10k_urgent.jsonl"
)


def _reward(r: dict, base: Optional[dict]) -> float:
    to = float(r.get("urgent_timeout_rate") or 0.0)
    ot = float(r.get("urgent_avg_overtime") or 0.0)
    sim = float(r.get("sim") or 80000)
    full = bool(r.get("full100"))
    valid = bool(r.get("valid"))
    # Stronger sim weight — dual KPI cannot claim wins with inflated makespan.
    score = -6.0 * to - 0.0015 * ot - 0.0016 * sim
    score += 2.0 if valid else -3.0
    score += 3.0 if full else -8.0
    if base:
        bto = float(base.get("urgent_timeout_rate") or 0.0)
        bsim = float(base.get("sim") or sim)
        if to > bto + 1e-9:
            score -= 5.0 * (to - bto) * 10.0
        else:
            score += 3.0 * (bto - to) * 10.0
        if full and bsim > 0:
            if sim > bsim * 1.02:
                score -= 10.0 * (sim - bsim) / max(bsim, 1.0)
            else:
                score += 5.0 * max(0.0, bsim - sim) / max(bsim, 1.0)
    return float(score)


def _trial_key(r: dict) -> tuple:
    to = r.get("urgent_timeout_rate")
    ot = r.get("urgent_avg_overtime")
    sim = r.get("sim")
    return (
        0 if r.get("full100") else 1,
        0 if not r.get("err") else 1,
        float(to) if to is not None else 1.0,
        float(sim) if sim is not None else 1e9,
        float(ot) if ot is not None else 1e9,
    )


def _run_trial(payload: dict, *, seed: int, explore: bool, temp: float) -> dict:
    os.environ["PYTHONHASHSEED"] = str(int(seed))
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_URGENT_PROMOTE"] = "1"
    os.environ["GREED_DOWNGRADE"] = "stagenet"
    os.environ["GREED_ASSIGN_RANK"] = "0"
    os.environ["GREED_PACE"] = "0"
    os.environ["GREED_ASSIGN_PURE"] = "1"
    os.environ["GREED_PURE_CTRL"] = "1"
    os.environ.setdefault("GREED_PURE_MO_AMP", "1.0")
    os.environ["GREED_PURE_MEET"] = str(payload.get("meet", "0"))
    os.environ.pop("GREED_ASSIGN_ORACLE", None)
    os.environ.pop("GREED_ASSIGN_RL", None)
    os.environ["GREED_FACN_CKPT"] = str(payload["facn"])
    if payload.get("fleet_ckpt"):
        os.environ["GREED_ASSIGN_CKPT"] = str(payload["fleet_ckpt"])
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
        temperature=float(temp),
        explore=bool(explore),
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
            result_tag="fleet_ppo",
            downgrade="stagenet",
        )
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    steps = [
        {
            "feats": s.feats.astype(np.float32),
            "action": int(s.action),
            "log_prob": float(s.log_prob),
        }
        for s in pol.rollout.steps
    ]
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    return {
        "idx": idx,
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
        "explore": bool(explore),
    }


def _run_one(payload: dict) -> dict:
    """Best-of-K: 1 greedy + (K-1) explore; PPO uses winning trial steps."""
    k = max(1, int(payload.get("pure_k") or 1))
    base_seed = int(payload.get("seed", 0))
    trials = [_run_trial(payload, seed=base_seed, explore=False, temp=1.0)]
    for t in range(1, k):
        temp = 1.0 + 0.15 * ((t % 3) + 1)
        trials.append(
            _run_trial(
                payload,
                seed=base_seed + 17 * t + 3,
                explore=True,
                temp=float(temp),
            )
        )
    best = min(trials, key=_trial_key)
    best["pure_k"] = k
    best["k_n_trials"] = len(trials)
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--maps-per-epoch", type=int, default=12)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--sim", type=int, default=80000)
    ap.add_argument("--wall", type=float, default=150.0)
    ap.add_argument(
        "--set",
        type=str,
        default="hard",
        choices=["hard5", "hard30", "hard120", "syn1000", "hard"],
    )
    ap.add_argument("--init", type=str, default=str(FLEET_CKPT_V3))
    ap.add_argument("--out", type=str, default=str(FLEET_CKPT_V3))
    ap.add_argument("--arch", type=str, default="v3")
    ap.add_argument("--freeze-pair", action="store_true")
    ap.add_argument("--meet", type=str, default="0")
    ap.add_argument("--hard-constraint", action="store_true", default=True)
    ap.add_argument(
        "--pure-k",
        type=int,
        default=4,
        help="Best-of-K concurrent trials per map (1 greedy + K-1 explore)",
    )
    ap.add_argument(
        "--best-out",
        type=str,
        default=str(CKPT / "fleet_assign_v3_ppo_bok_best.pt"),
        help="Best dual ckpt path (does not overwrite freeze best_dual)",
    )
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    init = Path(args.init)
    net = load_fleet_policy(init) if init.is_file() else None
    if net is None:
        net = make_fleet_net(args.arch)
        print(f"[fleet-ppo] cold {args.arch}", flush=True)
    else:
        print(f"[fleet-ppo] loaded {init} arch={getattr(net, 'arch', '?')}", flush=True)
    arch = str(getattr(net, "arch", args.arch))

    if args.freeze_pair:
        # v2-only path; v3 freezes score_head residual instead.
        if hasattr(net, "pair"):
            for p in net.pair.parameters():
                p.requires_grad = False
            params = list(net.pri.parameters()) + [net._mo_scale]
        else:
            for p in net.score_head.parameters():
                p.requires_grad = False
            params = list(net.pri.parameters()) + [net._mo_logit, net._res_scale]
    else:
        params = list(net.parameters())
    opt = Adam([p for p in params if p.requires_grad], lr=float(args.lr))

    hold = set()
    if HOLDOUT.is_file():
        hold = set(json.loads(HOLDOUT.read_text(encoding="utf-8"))["idxs"])

    if args.set == "syn1000" and SYN1000.is_file():
        pool = json.loads(SYN1000.read_text(encoding="utf-8"))["idxs"]
    elif HARD120.is_file():
        pool = json.loads(HARD120.read_text(encoding="utf-8"))["idxs"]
    else:
        pool = [13541, 14613, 18665, 19426, 19431]
    if args.set == "hard5":
        pool = [13541, 14613, 18665, 19426, 19431]
    elif args.set == "hard30":
        pool = pool[:30]
    elif args.set == "hard120":
        pool = pool[:120]
    elif args.set == "syn1000":
        pool = [i for i in pool[:1000] if i not in hold]
    elif args.set == "hard":
        # Hard regime from syn1000 train, exclude holdout.
        syn = set(json.loads(SYN1000.read_text(encoding="utf-8"))["idxs"]) if SYN1000.is_file() else set(pool)
        pool = []
        if BASE.is_file():
            with BASE.open(encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    i = int(rec.get("idx") or -1)
                    if i in syn and i not in hold and rec.get("regime") == "hard":
                        pool.append(i)

    reg = []
    if REG.is_file():
        rj = json.loads(REG.read_text(encoding="utf-8"))
        reg = list(rj.get("wall_fail") or []) + list(rj.get("hard_smoke") or [])
    reg = [i for i in reg if i in set(pool)]

    base: Dict[int, dict] = {}
    if BASE.is_file():
        want = set(int(i) for i in pool)
        with BASE.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                i = int(rec.get("idx") or -1)
                if i in want:
                    base[i] = rec

    facn = str(FACN if FACN.is_file() else CKPT / "facn_k_v1.pt")
    hist = []
    best_dual_score = -1e9
    for ep in range(int(args.epochs)):
        rng = np.random.default_rng(2000 + ep)
        n_map = min(int(args.maps_per_epoch), len(pool))
        picks = list(reg[: max(1, n_map // 3)]) if reg else []
        rest = [i for i in pool if i not in picks]
        need = n_map - len(picks)
        if need > 0 and rest:
            picks.extend(
                int(x) for x in rng.choice(rest, size=min(need, len(rest)), replace=False)
            )
        maps = picks[:n_map]
        sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        payloads = [
            {
                "idx": i,
                "state_dict": sd,
                "arch": arch,
                "facn": facn,
                "sim": args.sim,
                "wall": args.wall,
                "temperature": 1.0,
                "seed": 2000 + ep * 100 + j,
                "meet": args.meet,
                "pure_k": max(1, int(args.pure_k)),
                "fleet_ckpt": str(init) if init.is_file() else "",
            }
            for j, i in enumerate(maps)
        ]
        rows: List[dict] = []
        with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            futs = [ex.submit(_run_one, p) for p in payloads]
            for fut in as_completed(futs):
                rows.append(fut.result())

        valid_rows = [r for r in rows if not r.get("err")]
        rewards = [_reward(r, base.get(int(r["idx"]))) for r in valid_rows]
        if not rewards:
            print(f"[fleet-ppo] epoch {ep+1}: no valid rows", flush=True)
            continue
        adv_mean = float(np.mean(rewards))
        adv_std = float(np.std(rewards) + 1e-6)

        net.train()
        total_loss = 0.0
        n_upd = 0
        n_skip = 0
        for r, rew in zip(valid_rows, rewards):
            b = base.get(int(r["idx"])) or {}
            bsim = float(b.get("sim") or 0)
            asim = float(r["sim"]) if r.get("sim") is not None else 1e9
            bto = float(b.get("urgent_timeout_rate") or 0)
            ato = float(r["urgent_timeout_rate"])
            # Hard constraint: discard updates that inflate sim or lose full100.
            if args.hard_constraint:
                if (not r.get("full100")) or (bsim > 0 and asim > bsim * 1.02):
                    n_skip += 1
                    continue
                # Only positive advantage when timeout improves.
                if ato > bto + 1e-12 and rew >= 0:
                    rew = -abs(rew) - 1.0
            adv = (rew - adv_mean) / adv_std
            for s in r["steps"]:
                feats = torch.as_tensor(s["feats"], dtype=torch.float32)
                logits = _ppo_scores(net, feats)
                logp = F.log_softmax(logits, dim=0)[int(s["action"])]
                loss = -logp * float(adv)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in net.parameters() if p.requires_grad], 1.0
                )
                opt.step()
                total_loss += float(loss.item())
                n_upd += 1

        to_m = float(np.mean([r["urgent_timeout_rate"] for r in valid_rows]))
        full_m = float(np.mean([1.0 if r["full100"] else 0.0 for r in valid_rows]))
        sims = [r["sim"] for r in valid_rows if r.get("sim") is not None and r.get("full100")]
        sim_m = float(np.mean(sims)) if sims else float("nan")
        # Dual proxy on train batch vs baseline.
        to_rels, sim_rels = [], []
        for r in valid_rows:
            b = base.get(int(r["idx"])) or {}
            bt = float(b.get("urgent_timeout_rate") or 0)
            at = float(r["urgent_timeout_rate"])
            if bt > 1e-9:
                to_rels.append((bt - at) / bt)
            bsim = float(b.get("sim") or 0)
            if r.get("full100") and bsim > 0 and r.get("sim") is not None:
                sim_rels.append((bsim - float(r["sim"])) / bsim)
        dual_score = (float(np.mean(to_rels)) if to_rels else -1.0) + (
            0.5 * float(np.mean(sim_rels)) if sim_rels else -0.5
        )
        print(
            f"[fleet-ppo] ep={ep+1}/{args.epochs} K={int(args.pure_k)} "
            f"R={adv_mean:.3f} loss={total_loss/max(1,n_upd):.4f} to={to_m:.3f} "
            f"full100={full_m:.2f} sim={sim_m:.0f} n={len(rewards)} "
            f"skip={n_skip} dual~{dual_score:.3f}",
            flush=True,
        )
        hist.append(
            {
                "ep": ep + 1,
                "R": adv_mean,
                "to": to_m,
                "full100": full_m,
                "sim": sim_m,
                "dual_score": dual_score,
                "skip": n_skip,
                "pure_k": int(args.pure_k),
            }
        )
        save_fleet_policy(net, Path(args.out), epoch=ep + 1, hist=hist)
        best_path = Path(args.best_out)
        if dual_score > best_dual_score and full_m >= 0.9:
            best_dual_score = dual_score
            save_fleet_policy(
                net,
                best_path,
                note="ppo_bok_best",
                dual_score=dual_score,
                hist=hist,
            )
            print(f"[fleet-ppo] best-dual → {best_path}", flush=True)

    path = save_fleet_policy(net, Path(args.out), note="ppo_constrained", hist=hist)
    (OUT / "ppo_hist.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")
    print(f"[fleet-ppo] saved {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
