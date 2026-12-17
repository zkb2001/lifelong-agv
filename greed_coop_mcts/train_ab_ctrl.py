"""On-policy dual PPO for A+B control (timeout primary, sim constrained)."""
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

from greed_coop_mcts.ab_ctrl_net import AB_CKPT, ABCtrlNet, load_ab_ctrl, save_ab_ctrl
from greed_coop_mcts.paths import CKPT, RESULTS

OUT = RESULTS / "ab_ctrl"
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


def _reward(r: dict, base: Optional[dict]) -> float:
    to = float(r.get("urgent_timeout_rate") or 0.0)
    ot = float(r.get("urgent_avg_overtime") or 0.0)
    sim = float(r.get("sim") or 80000)
    full = bool(r.get("full100"))
    valid = bool(r.get("valid"))
    score = -8.0 * to - 0.0015 * ot - 0.0012 * sim
    score += 2.0 if valid else -3.0
    score += 3.0 if full else -8.0
    if base:
        bto = float(base.get("urgent_timeout_rate") or 0.0)
        bsim = float(base.get("sim") or sim)
        if to > bto + 1e-9:
            score -= 50.0 * (to - bto)
        else:
            score += 40.0 * (bto - to)
        if full and bsim > 0:
            if sim > bsim * 1.02:
                score -= 12.0 * (sim - bsim) / max(bsim, 1.0)
            else:
                score += 6.0 * max(0.0, bsim - sim) / max(bsim, 1.0)
    return float(score)


def _run_one(payload: dict) -> dict:
    os.environ["PYTHONHASHSEED"] = str(int(payload.get("seed", 0)))
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_URGENT_PROMOTE"] = "1"
    os.environ["GREED_DOWNGRADE"] = "stagenet"
    os.environ["GREED_ASSIGN_RANK"] = "0"
    os.environ["GREED_PACE"] = "0"
    os.environ["GREED_ASSIGN_AB"] = "1"
    os.environ.pop("GREED_ASSIGN_PURE", None)
    os.environ.pop("GREED_ASSIGN_ORACLE", None)
    os.environ.pop("GREED_ASSIGN_RL", None)
    os.environ["GREED_FACN_CKPT"] = str(payload["facn"])
    import sys

    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)

    from greed_coop_mcts.ab_ctrl_net import ABCtrlNet
    from greed_coop_mcts.ab_ctrl_policy import ABCtrlPolicy
    from greed_coop_mcts.solve import solve
    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    net = ABCtrlNet()
    net.load_state_dict(payload["state_dict"], strict=False)
    pol = ABCtrlPolicy(
        net,
        device="cpu",
        temperature=float(payload.get("temperature", 1.0)),
        explore=True,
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
            result_tag="ab_ctrl_ppo",
            downgrade="stagenet",
        )
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    steps = []
    for s in pol.rollout.steps:
        steps.append(
            {
                "gate_ctx": s.gate_ctx.astype(np.float32),
                "agv_x": s.agv_x.astype(np.float32),
                "task_x": s.task_x.astype(np.float32),
                "pair_x": s.pair_x.astype(np.float32),
                "mask": s.mask.astype(np.bool_),
                "defer": int(s.defer),
                "pair_flat": int(s.pair_flat),
                "log_prob": float(s.log_prob),
            }
        )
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
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--maps-per-epoch", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--sim", type=int, default=80000)
    ap.add_argument("--wall", type=float, default=150.0)
    ap.add_argument("--set", type=str, default="hard", choices=["hard5", "hard30", "hard120", "hard"])
    ap.add_argument("--init", type=str, default="")
    ap.add_argument("--out", type=str, default=str(AB_CKPT))
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    init = Path(args.init) if args.init else AB_CKPT
    net = load_ab_ctrl(init) if init.is_file() else None
    if net is None:
        net = ABCtrlNet()
        print("[ab-ppo] cold ab_v2", flush=True)
    else:
        print(f"[ab-ppo] loaded {init}", flush=True)

    opt = Adam(net.parameters(), lr=float(args.lr))
    hold = set()
    if HOLDOUT.is_file():
        hold = set(json.loads(HOLDOUT.read_text(encoding="utf-8"))["idxs"])
    if args.set == "hard5":
        pool = [13541, 14613, 18665, 19426, 19431]
    elif HARD120.is_file():
        pool = json.loads(HARD120.read_text(encoding="utf-8"))["idxs"]
        if args.set == "hard30":
            pool = pool[:30]
        elif args.set == "hard120":
            pool = pool[:120]
        else:
            # hard: exclude holdout
            pool = [i for i in pool if i not in hold]
    else:
        pool = [13541, 14613, 18665, 19426, 19431]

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
    best_dual = -1e9
    for ep in range(int(args.epochs)):
        rng = np.random.default_rng(3000 + ep)
        n_map = min(int(args.maps_per_epoch), len(pool))
        maps = [int(x) for x in rng.choice(pool, size=n_map, replace=False)]
        sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        payloads = [
            {
                "idx": i,
                "state_dict": sd,
                "facn": facn,
                "sim": args.sim,
                "wall": args.wall,
                "temperature": 1.0,
                "seed": 3000 + ep * 100 + j,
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
            print(f"[ab-ppo] epoch {ep+1}: no valid rows", flush=True)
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
            if (not r.get("full100")) or (bsim > 0 and asim > bsim * 1.05):
                n_skip += 1
                continue
            adv = (rew - adv_mean) / adv_std
            for s in r["steps"]:
                gate = torch.as_tensor(s["gate_ctx"], dtype=torch.float32)
                defer_logit, _, _ = net.defer_and_steal(gate)
                d_dist = torch.distributions.Bernoulli(logits=defer_logit)
                d_lp = d_dist.log_prob(torch.tensor(float(s["defer"])))
                ax = torch.as_tensor(s["agv_x"], dtype=torch.float32)
                tx = torch.as_tensor(s["task_x"], dtype=torch.float32)
                px = s.get("pair_x")
                if px is None:
                    px = np.zeros(
                        (ax.shape[0], tx.shape[0], 6), dtype=np.float32
                    )
                px_t = torch.as_tensor(px, dtype=torch.float32)
                mask = torch.as_tensor(s["mask"], dtype=torch.bool)
                scores = net.scores(ax, tx, px_t).reshape(-1)
                flat_mask = mask.reshape(-1)
                logits = scores.masked_fill(~flat_mask, -1e9)
                if int(s["pair_flat"]) < 0 or int(s["pair_flat"]) >= logits.numel():
                    continue
                p_lp = F.log_softmax(logits, dim=0)[int(s["pair_flat"])]
                loss = -(d_lp + p_lp) * float(adv)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                total_loss += float(loss.item())
                n_upd += 1

        to_m = float(np.mean([r["urgent_timeout_rate"] for r in valid_rows]))
        full_m = float(np.mean([1.0 if r["full100"] else 0.0 for r in valid_rows]))
        sims = [r["sim"] for r in valid_rows if r.get("sim") is not None and r.get("full100")]
        sim_m = float(np.mean(sims)) if sims else float("nan")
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
            f"[ab-ppo] ep={ep+1}/{args.epochs} R={adv_mean:.3f} "
            f"loss={total_loss/max(1,n_upd):.4f} to={to_m:.3f} "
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
            }
        )
        out_p = Path(args.out)
        if dual_score > best_dual and full_m >= 0.8:
            best_dual = dual_score
            best_p = out_p.with_name(out_p.stem + "_best_dual" + out_p.suffix)
            save_ab_ctrl(
                net, best_p, note="ab_best_dual", dual_score=dual_score, hist=hist
            )
            save_ab_ctrl(
                net, out_p, note="ab_best_dual", dual_score=dual_score, hist=hist
            )
            print(f"[ab-ppo] best → {best_p}", flush=True)

    out_p = Path(args.out)
    last_p = out_p.with_name(out_p.stem + "_last" + out_p.suffix)
    path = save_ab_ctrl(net, last_p, note="ab_ppo_last", hist=hist)
    print(f"[ab-ppo] last-epoch → {path} (deploy ckpt kept at best if any)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
