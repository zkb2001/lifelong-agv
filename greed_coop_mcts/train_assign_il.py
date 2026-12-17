"""Imitation learning for AssignNet from SLAOraclePolicy dumps.

  python -m greed_coop_mcts.train_assign_il --maps 24 --epochs 8
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW

from greed_coop_mcts.assign_net import (
    ASSIGN_IL_CKPT,
    AssignPriorityNet,
    save_assign_policy,
)
from greed_coop_mcts.paths import CKPT, MAP_EXPORTS_ASSIGN_TRAIN, RESULTS

OUT = RESULTS / "assign_il"
FACN = CKPT / "facn_k_v1_2.pt"
HARD5 = [13541, 14613, 18665, 19426, 19431]


def _run_oracle_episode(payload: dict) -> dict:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_URGENT_PROMOTE"] = "1"
    os.environ["GREED_DOWNGRADE"] = "stagenet"
    os.environ["GREED_ASSIGN_ORACLE"] = "1"
    os.environ.pop("GREED_ASSIGN_RL", None)
    os.environ["GREED_ASSIGN_RANK"] = "0"
    os.environ["GREED_PACE"] = "0"
    if payload.get("facn"):
        os.environ["GREED_FACN_CKPT"] = str(payload["facn"])

    import sys

    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)

    from greed_coop_mcts.sla_oracle import SLAOraclePolicy
    from greed_coop_mcts.solve import solve
    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    pol = SLAOraclePolicy(dump_il=True)  # teacher labels for BC
    idx = int(payload["idx"])
    exports = Path(payload["exports"]) if payload.get("exports") else None
    err = None
    r: Dict[str, Any] = {}
    t0 = time.perf_counter()
    try:
        meta = load_synth_meta(idx, exports=exports) if exports else load_synth_meta(idx)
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
            result_tag="assign_il_dump",
            downgrade="stagenet",
        )
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    steps = []
    for s in pol.rollout.steps:
        n_pair = int(s.feats.shape[0]) if getattr(s, "feats", None) is not None else 0
        exp = int(s.expert_action)
        steps.append(
            {
                "feats": s.feats.tolist(),
                "action": int(s.action),
                "expert_action": exp,
                "defer": int(exp >= n_pair),
            }
        )
    return {
        "idx": idx,
        "ok": err is None,
        "err": err,
        "timeout": float(r.get("urgent_timeout_rate") or 0.0),
        "overtime": float(r.get("urgent_avg_overtime") or 0.0),
        "sim": r.get("sim_time"),
        "done": int(r.get("tasks_completed") or 0),
        "wall": round(time.perf_counter() - t0, 2),
        "n_steps": len(steps),
        "steps": steps,
    }


def _train_bc(steps: List[dict], *, epochs: int, lr: float, device: str) -> AssignPriorityNet:
    net = AssignPriorityNet().to(device)
    opt = AdamW(net.parameters(), lr=float(lr), weight_decay=1e-4)
    rng = random.Random(0)
    margin = 0.5
    for ep in range(1, int(epochs) + 1):
        rng.shuffle(steps)
        losses = []
        for s in steps:
            feats = np.asarray(s["feats"], dtype=np.float32)
            if feats.ndim != 2 or feats.shape[0] < 2:
                continue
            n = int(feats.shape[0])
            raw = int(s.get("expert_action", s.get("action", 0)))
            defer = bool(s.get("defer")) or raw >= n
            x = torch.as_tensor(feats, device=device)
            pair_logits = net.score_pairs(x)
            if defer:
                logits = torch.cat(
                    [pair_logits, net.defer_logit(x).reshape(1)], dim=0
                )
                act = n
            else:
                logits = pair_logits
                act = max(0, min(raw, n - 1))
            y = torch.tensor(act, device=device)
            ce = F.cross_entropy(logits.unsqueeze(0), y.unsqueeze(0))
            best = logits[act]
            pw = torch.relu(margin - (best - logits)).mean()
            loss = ce + 0.3 * pw
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        print(
            f"[il] ep={ep} n={len(steps)} used={len(losses)} "
            f"loss={sum(losses)/max(1,len(losses)):.4f}",
            flush=True,
        )
    return net


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sim", type=int, default=8000)
    ap.add_argument("--wall", type=float, default=120.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--exports", type=str, default=str(MAP_EXPORTS_ASSIGN_TRAIN))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    exports = Path(args.exports)
    idxs: List[int] = []
    idx_json = exports / "index.json"
    if idx_json.is_file():
        data = json.loads(idx_json.read_text(encoding="utf-8"))
        hard = [int(e["idx"]) for e in data if str(e.get("regime") or "").lower() in ("hard",)]
        rng = random.Random(0)
        rng.shuffle(hard)
        idxs = hard[: int(args.maps)]
    if not idxs:
        idxs = HARD5
    print(f"[il] dump oracle n={len(idxs)} workers={args.workers}", flush=True)

    payloads = [
        {
            "idx": i,
            "exports": str(exports) if exports.is_dir() else "",
            "sim": int(args.sim),
            "wall": float(args.wall),
            "facn": str(FACN) if FACN.is_file() else "",
        }
        for i in idxs
    ]
    rows = []
    steps: List[dict] = []
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = {ex.submit(_run_oracle_episode, p): p["idx"] for p in payloads}
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            steps.extend(r.get("steps") or [])
            print(
                f"  SYN_{r['idx']} to={r['timeout']:.3f} sim={r.get('sim')} "
                f"steps={r['n_steps']} wall={r['wall']}s"
                + (f" ERR={r['err']}" if r.get("err") else ""),
                flush=True,
            )
    dump_path = OUT / "oracle_dump.json"
    slim = [{k: v for k, v in r.items() if k != "steps"} for r in rows]
    dump_path.write_text(json.dumps(slim, indent=2), encoding="utf-8")
    print(f"[il] collected {len(steps)} claim steps → train", flush=True)
    if not steps:
        print("[il] no steps; skip train", flush=True)
        return 1
    net = _train_bc(steps, epochs=int(args.epochs), lr=float(args.lr), device=args.device)
    out = save_assign_policy(
        net, ASSIGN_IL_CKPT, epochs=int(args.epochs), n_steps=len(steps)
    )
    print(json.dumps({"ckpt": str(out), "n_steps": len(steps)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
