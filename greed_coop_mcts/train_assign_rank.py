"""Offline pairwise ranking residual for assign cost (preference IL).

Builds synthetic preference pairs: for Urgent tasks, prefer the AGV/path with
lower ETA miss / clearer approach. Trains RankResidualNet; rule_blend≥1 at
inference.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW

from greed_coop_mcts.assign_rank import (
    RANK_CKPT,
    RANK_FEAT,
    RankResidualNet,
    rank_features,
    save_rank,
)


def _synth_pair(rng: random.Random) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (feat_better, feat_worse, 1) for margin ranking."""
    # Shared task context
    urg = 1.0
    rt = rng.randint(80, 360)
    now = rng.randint(0, 200)
    slack0 = float(rt - now)

    def _one(*, better: bool) -> np.ndarray:
        if better:
            d_pick = rng.uniform(2, 18)
            cong = rng.uniform(0, 12)
            unload = rng.uniform(0, 2)
        else:
            d_pick = rng.uniform(12, 40)
            cong = rng.uniform(8, 40)
            unload = rng.uniform(1, 6)
        d_trip = rng.uniform(5, 35)
        dest_load = rng.uniform(0, 4)
        task = {"priority": "Urgent", "remaining_time": rt}
        return rank_features(
            task=task,
            d_pick=d_pick,
            d_trip=d_trip,
            dest_load=dest_load,
            path_cong_pick=cong,
            path_cong_trip=0.5 * cong,
            unload_near=unload,
            now=now,
            release_t=0,
        )

    # Also mix Normal pairs (prefer lower cong+pick)
    if rng.random() < 0.25:
        urg = 0.0
        task_n = {"priority": "Normal", "remaining_time": "None"}

        def _n(*, better: bool) -> np.ndarray:
            d_pick = rng.uniform(2, 15) if better else rng.uniform(15, 45)
            cong = rng.uniform(0, 10) if better else rng.uniform(10, 35)
            return rank_features(
                task=task_n,
                d_pick=d_pick,
                d_trip=rng.uniform(5, 30),
                dest_load=rng.uniform(0, 5),
                path_cong_pick=cong,
                path_cong_trip=0.0,
                unload_near=rng.uniform(0, 4),
                now=now,
                release_t=0,
            )

        return _n(better=True), _n(better=False), 1

    return _one(better=True), _one(better=False), 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--pairs", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--out", type=str, default=str(RANK_CKPT))
    args = ap.parse_args()

    rng = random.Random(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))

    pairs = [_synth_pair(rng) for _ in range(int(args.pairs))]
    net = RankResidualNet(feat_dim=RANK_FEAT).to(args.device)
    opt = AdamW(net.parameters(), lr=float(args.lr), weight_decay=1e-4)
    margin = 1.0

    for ep in range(1, int(args.epochs) + 1):
        rng.shuffle(pairs)
        losses = []
        for i in range(0, len(pairs), int(args.batch)):
            batch = pairs[i : i + int(args.batch)]
            a = torch.as_tensor(
                np.stack([p[0] for p in batch]),
                dtype=torch.float32,
                device=args.device,
            )
            b = torch.as_tensor(
                np.stack([p[1] for p in batch]),
                dtype=torch.float32,
                device=args.device,
            )
            # Lower residual cost for better pair → score_a < score_b
            sa = net(a)
            sb = net(b)
            loss = F.margin_ranking_loss(
                sb, sa, torch.ones_like(sa), margin=margin
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        if ep % 5 == 0 or ep == 1:
            print(
                f"[rank] ep={ep} loss={sum(losses)/max(1,len(losses)):.4f}",
                flush=True,
            )

    out = save_rank(
        net,
        Path(args.out),
        epochs=int(args.epochs),
        pairs=int(args.pairs),
        seed=int(args.seed),
    )
    meta = {"out": str(out), "epochs": int(args.epochs), "pairs": int(args.pairs)}
    print(json.dumps(meta), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
