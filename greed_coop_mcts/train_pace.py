"""Train PACE-lite externality head (supervised on synthetic wait targets)."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW

from greed_coop_mcts.pace_net import (
    PACE_CKPT,
    PACE_FEAT,
    PaceNet,
    heuristic_pace,
    pace_features,
    save_pace,
)


def _sample(rng: random.Random) -> tuple[np.ndarray, float]:
    d_pick = rng.uniform(1, 45)
    d_trip = rng.uniform(5, 40)
    path_cong = rng.uniform(0, 50)
    dest_load = rng.uniform(0, 8)
    unload_near = rng.uniform(0, 6)
    urgent = rng.random() < 0.35
    feat = pace_features(
        d_pick=d_pick,
        d_trip=d_trip,
        path_cong=path_cong,
        dest_load=dest_load,
        unload_near=unload_near,
        urgent=urgent,
        busy_ratio=rng.uniform(0.2, 0.95),
        fleet_n=float(rng.randint(6, 28)),
    )
    # Teacher = heuristic + noise (offline proxy for short-horizon wait).
    y = heuristic_pace(
        d_pick=d_pick,
        d_trip=d_trip,
        path_cong=path_cong,
        dest_load=dest_load,
        unload_near=unload_near,
        urgent=urgent,
    ) + rng.gauss(0, 0.4)
    y = float(max(0.0, y))
    return feat, y


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--out", type=str, default=str(PACE_CKPT))
    args = ap.parse_args()

    rng = random.Random(int(args.seed))
    torch.manual_seed(int(args.seed))
    data = [_sample(rng) for _ in range(int(args.n))]
    net = PaceNet(feat_dim=PACE_FEAT).to(args.device)
    opt = AdamW(net.parameters(), lr=float(args.lr), weight_decay=1e-4)

    for ep in range(1, int(args.epochs) + 1):
        rng.shuffle(data)
        losses = []
        for i in range(0, len(data), int(args.batch)):
            batch = data[i : i + int(args.batch)]
            x = torch.as_tensor(
                np.stack([b[0] for b in batch]),
                dtype=torch.float32,
                device=args.device,
            )
            y = torch.as_tensor(
                [b[1] for b in batch], dtype=torch.float32, device=args.device
            )
            pred = net(x)
            loss = F.smooth_l1_loss(pred, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        if ep % 5 == 0 or ep == 1:
            print(
                f"[pace] ep={ep} loss={sum(losses)/max(1,len(losses)):.4f}",
                flush=True,
            )

    out = save_pace(net, Path(args.out), epochs=int(args.epochs), n=int(args.n))
    print(json.dumps({"out": str(out)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
