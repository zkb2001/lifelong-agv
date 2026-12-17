"""DEPRECATED scaffold: free-explore assign RL (failed on Urgent SLA val).

Kept only as skeleton for residual IL / ranking reuse. Do not train as the
default path — prefer ``train_assign_rank`` + rule D-TP/DAD.

Usage (research only):
  python -m greed_coop_mcts.train_assign_rl --epochs 8 --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

from greed_coop_mcts.assign_net import (
    ASSIGN_CKPT,
    AssignPolicy,
    AssignPriorityNet,
    save_assign_policy,
)
from greed_coop_mcts.paths import CKPT, MAP_EXPORTS_ASSIGN_TRAIN, PKG_ROOT, RESULTS
from greed_coop_mcts.urgent_tasks import inject_urgent_csv

TRAIN_EXPORTS = MAP_EXPORTS_ASSIGN_TRAIN
OUT_DIR = RESULTS / "assign_rl"
FACN_CKPT = CKPT / "facn_k_v1_2.pt"


def _index_by_regime(root: Path) -> Dict[str, List[int]]:
    idx_path = root / "index.json"
    data = json.loads(idx_path.read_text(encoding="utf-8"))
    by: Dict[str, List[int]] = {"easy": [], "mid": [], "hard": []}
    for e in data:
        r = str(e.get("regime") or "").lower()
        if r == "medium":
            r = "mid"
        if r in by:
            by[r].append(int(e["idx"]))
    return {k: sorted(set(v)) for k, v in by.items()}


def _inject_all(root: Path, *, frac: float, seed: int) -> None:
    n = 0
    for p in sorted(root.glob("SYN_*_task.csv")):
        inject_urgent_csv(p, frac=frac, seed=seed + n, inplace=True)
        n += 1
    print(f"[assign_rl] injected urgent into {n} task CSVs", flush=True)


def _run_episode(payload: dict) -> dict:
    """Worker: one map episode with explore policy; return metrics + trajectory."""
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_URGENT_PROMOTE"] = "1"
    os.environ["GREED_DOWNGRADE"] = "stagenet"
    if payload.get("facn"):
        os.environ["GREED_FACN_CKPT"] = str(payload["facn"])
    # Always pass policy via kwargs (state_dict), not env ckpt (explore).
    os.environ.pop("GREED_ASSIGN_RL", None)
    os.environ.pop("GREED_ASSIGN_EXPLORE", None)

    import sys

    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)

    from greed_coop_mcts.assign_net import AssignPolicy, AssignPriorityNet
    from greed_coop_mcts.solve import solve
    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    net = AssignPriorityNet()
    net.load_state_dict(payload["state_dict"])
    net.train()
    pol = AssignPolicy(
        net,
        device="cpu",
        temperature=float(payload.get("temperature", 1.0)),
        explore=True,
        rule_blend=float(payload.get("rule_blend", 0.0)),
    )
    idx = int(payload["idx"])
    exports = Path(payload["exports"])
    t0 = time.perf_counter()
    err = None
    r: Dict[str, Any] = {}
    try:
        meta = load_synth_meta(idx, exports=exports)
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
            use_assign_rl=False,
            assign_policy=pol,
            assign_rl_explore=True,
            result_tag="assign_rl_train",
            downgrade="stagenet",
        )
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"

    steps = []
    for s in pol.rollout.steps:
        steps.append(
            {
                "feats": s.feats.tolist(),
                "action": int(s.action),
                "log_prob": float(s.log_prob),
                "entropy": float(s.entropy),
                "dense_r": float(s.dense_r),
                "expert_action": int(s.expert_action),
            }
        )
    to_rate = float(r.get("urgent_timeout_rate") or 0.0)
    avg_ot = float(r.get("urgent_avg_overtime") or 0.0)
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    # Episode return: primary SLA + mild throughput.
    episode_r = (
        -10.0 * to_rate
        - 0.002 * avg_ot
        + 0.5 * (done / max(1, total))
    )
    return {
        "idx": idx,
        "regime": payload.get("regime"),
        "ok": err is None,
        "err": err,
        "to_rate": to_rate,
        "avg_ot": avg_ot,
        "done": done,
        "total": total,
        "wall": round(time.perf_counter() - t0, 2),
        "episode_r": episode_r,
        "steps": steps,
        "n_steps": len(steps),
    }


def _update(
    net: AssignPriorityNet,
    opt: Adam,
    batch: List[dict],
    *,
    baseline: float,
    ent_coef: float,
    bc_coef: float,
    device: str,
) -> Tuple[float, float]:
    if not batch:
        return 0.0, baseline
    losses = []
    rets = []
    for ep in batch:
        if not ep.get("ok") or not ep.get("steps"):
            continue
        R = float(ep["episode_r"])
        rets.append(R)
        adv = R - float(baseline)
        for i, st in enumerate(ep["steps"]):
            feats = torch.as_tensor(
                st["feats"], dtype=torch.float32, device=device
            )
            logits = net.score_pairs(feats)
            dist = torch.distributions.Categorical(logits=logits)
            act = torch.tensor(int(st["action"]), device=device)
            # Recompute log_prob under current net (on-policy approx within batch).
            logp = dist.log_prob(act)
            # Bootstrap remaining dense rewards into advantage lightly.
            dense_tail = sum(float(s["dense_r"]) for s in ep["steps"][i:])
            a = float(adv) + 0.3 * float(dense_tail)
            ent = dist.entropy()
            step_loss = -(logp * a) - float(ent_coef) * ent
            # BC anchor toward rule expert — keeps exploration from collapsing SLA.
            exp_a = int(st.get("expert_action", -1))
            if exp_a >= 0 and exp_a < int(feats.shape[0]) and float(bc_coef) > 0:
                step_loss = step_loss + float(bc_coef) * F.cross_entropy(
                    logits.unsqueeze(0),
                    torch.tensor([exp_a], device=device),
                )
            losses.append(step_loss)
            # Priority head: push boost up when episode SLA is good & urgent feats.
            if a > 0:
                pri_in = torch.zeros(1, 8, device=device)
                row = feats[int(st["action"])]
                if float(row[3].item()) > 0.5:
                    pri_in[0, 0] = 1.0
                    pri_in[0, 1] = row[4]
                    pri_in[0, 2] = row[5]
                    pri_in[0, 3] = row[6]
                    pri_in[0, 4] = row[14]
                    pri_in[0, 7] = row[13]
                    boost = net.priority_boost(pri_in)
                    losses.append(-0.05 * a * boost.mean())

    if not losses:
        return 0.0, baseline
    loss = torch.stack(losses).mean()
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    mean_r = float(np.mean(rets)) if rets else baseline
    new_base = 0.9 * float(baseline) + 0.1 * mean_r
    return float(loss.item()), float(new_base)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exports", type=str, default=str(TRAIN_EXPORTS))
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-maps", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=0.02)
    ap.add_argument("--bc-coef", type=float, default=0.5)
    ap.add_argument("--rule-blend", type=float, default=1.0)
    ap.add_argument("--reinit", action="store_true", help="ignore resume weights")
    ap.add_argument(
        "--device",
        type=str,
        default="auto",
        help="cpu|cuda|auto (auto→cuda if available)",
    )
    ap.add_argument("--temperature", type=float, default=1.1)
    ap.add_argument("--wall", type=float, default=90.0)
    ap.add_argument("--sim", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--urgent-frac", type=float, default=0.12)
    ap.add_argument("--skip-inject", action="store_true")
    ap.add_argument("--out", type=str, default=str(ASSIGN_CKPT))
    ap.add_argument(
        "--resume",
        type=str,
        default="",
        help="resume weights from ckpt (default: --out if exists)",
    )
    ap.add_argument(
        "--curriculum",
        type=str,
        default="easy,easy,mid,mid,hard,hard",
        help="comma regimes per epoch (cycled/truncated to --epochs)",
    )
    args = ap.parse_args()

    exports = Path(args.exports)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not (exports / "index.json").is_file():
        print(f"missing train maps at {exports}", flush=True)
        return 1
    if not args.skip_inject:
        _inject_all(exports, frac=float(args.urgent_frac), seed=int(args.seed))

    by = _index_by_regime(exports)
    print(
        f"[assign_rl] maps easy={len(by['easy'])} mid={len(by['mid'])} "
        f"hard={len(by['hard'])}",
        flush=True,
    )
    rng = random.Random(int(args.seed))
    dev_arg = str(args.device).strip().lower()
    if dev_arg == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif dev_arg.startswith("cuda"):
        if not torch.cuda.is_available():
            print("[assign_rl] CUDA requested but unavailable → cpu", flush=True)
            device = "cpu"
        else:
            device = "cuda"
    else:
        device = "cpu"
    print(
        f"[assign_rl] device={device}"
        + (
            f" name={torch.cuda.get_device_name(0)}"
            if device == "cuda"
            else ""
        ),
        flush=True,
    )
    net = AssignPriorityNet().to(device)
    resume_path = Path(args.resume) if str(args.resume).strip() else Path(args.out)
    hist: List[dict] = []
    hist_path = OUT_DIR / "train_hist.json"
    if hist_path.is_file():
        try:
            hist = json.loads(hist_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            hist = []
    if resume_path.is_file() and not bool(args.reinit):
        blob = torch.load(resume_path, map_location=device, weights_only=False)
        net.load_state_dict(blob["state_dict"])
        print(f"[assign_rl] resumed {resume_path}", flush=True)
    elif bool(args.reinit):
        print("[assign_rl] reinit fresh weights", flush=True)
        hist = []
    opt = Adam(net.parameters(), lr=float(args.lr))
    baseline = float(hist[-1]["baseline"]) if hist else 0.0
    cur = [x.strip() for x in str(args.curriculum).split(",") if x.strip()]
    if not cur:
        cur = ["easy", "mid", "hard"]
    facn = str(FACN_CKPT) if FACN_CKPT.is_file() else ""
    ep0 = int(hist[-1]["epoch"]) if hist else 0

    for ep in range(1, int(args.epochs) + 1):
        ep_id = ep0 + ep
        regime = cur[(ep - 1) % len(cur)]
        if regime == "medium":
            regime = "mid"
        pool = list(by.get(regime) or [])
        if not pool:
            pool = list(by["mid"] or by["easy"] or by["hard"])
        pick = pool[:]
        rng.shuffle(pick)
        pick = pick[: int(args.batch_maps)]
        # Always ship CPU weights to workers (sim is CPU-bound).
        net_cpu_state = {
            k: v.detach().cpu().contiguous().clone()
            for k, v in net.state_dict().items()
        }
        payloads = [
            {
                "idx": i,
                "regime": regime,
                "exports": str(exports),
                "state_dict": net_cpu_state,
                "wall": float(args.wall),
                "sim": int(args.sim),
                "temperature": float(args.temperature),
                "rule_blend": float(args.rule_blend),
                "facn": facn,
            }
            for i in pick
        ]
        print(
            f"[assign_rl] epoch={ep_id} (+{ep}/{args.epochs}) regime={regime} "
            f"n={len(payloads)} workers={args.workers} update_device={device}",
            flush=True,
        )
        batch: List[dict] = []
        with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            futs = [ex.submit(_run_episode, p) for p in payloads]
            for fut in as_completed(futs):
                batch.append(fut.result())
        ok = [b for b in batch if b.get("ok")]
        to_mean = float(np.mean([b["to_rate"] for b in ok])) if ok else 0.0
        r_mean = float(np.mean([b["episode_r"] for b in ok])) if ok else 0.0
        # Keep net+opt on a single device for Adam (no mid-epoch device hops).
        loss, baseline = _update(
            net,
            opt,
            ok,
            baseline=baseline,
            ent_coef=float(args.ent_coef),
            bc_coef=float(args.bc_coef),
            device=device,
        )
        row = {
            "epoch": ep_id,
            "regime": regime,
            "n_ok": len(ok),
            "n_err": len(batch) - len(ok),
            "to_rate_mean": round(to_mean, 5),
            "episode_r_mean": round(r_mean, 5),
            "loss": round(loss, 5),
            "baseline": round(baseline, 5),
        }
        hist.append(row)
        print(f"[assign_rl] {row}", flush=True)
        save_assign_policy(
            net,
            Path(args.out),
            epoch=ep_id,
            hist=hist,
            regime=regime,
        )
        (OUT_DIR / "train_hist.json").write_text(
            json.dumps(hist, indent=2), encoding="utf-8"
        )

    print(f"[assign_rl] saved {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
