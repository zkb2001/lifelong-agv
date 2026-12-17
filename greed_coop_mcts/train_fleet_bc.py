"""BC on filtered teacher dump (dual-filtered / hard-weighted)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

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

DUMP = RESULTS / "fleet_teacher" / "teacher_dump_filtered_hard_dual.json"
MEET0 = CKPT / "fleet_assign_v2_meet0.pt"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=str, default=str(DUMP))
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-steps", type=int, default=100000)
    ap.add_argument("--batch", type=int, default=32, help="Grad-accum microbatch")
    ap.add_argument("--init", type=str, default="")
    ap.add_argument("--arch", type=str, default="v3")
    ap.add_argument("--easy-weight", type=float, default=0.1)
    ap.add_argument("--out", type=str, default=str(FLEET_CKPT_V3))
    args = ap.parse_args()

    dump_path = Path(args.dump)
    init = Path(args.init) if args.init else (
        FLEET_CKPT_V3 if FLEET_CKPT_V3.is_file() else Path("")
    )
    net = load_fleet_policy(init) if init.is_file() else None
    if net is None:
        net = make_fleet_net(args.arch)
        print(f"[fleet-bc] cold {args.arch}", flush=True)
    else:
        print(f"[fleet-bc] init {init} arch={getattr(net, 'arch', '?')}", flush=True)

    if not dump_path.is_file():
        print(f"[fleet-bc] missing {dump_path}; saving decoder-prior ckpt only", flush=True)
        save_fleet_policy(net, Path(args.out), note="no_filtered_dump")
        return 0

    dumps = json.loads(dump_path.read_text(encoding="utf-8"))
    pairs = []
    weights = []
    for d in dumps:
        reg = str(d.get("regime") or "hard")
        w = float(args.easy_weight) if reg == "easy" else 1.0
        for s in d.get("steps") or []:
            feats = np.asarray(s["feats"], dtype=np.float32)
            act = int(s["action"])
            if feats.ndim != 2 or act < 0 or act >= feats.shape[0]:
                continue
            pairs.append((feats, act))
            weights.append(w)
    if len(pairs) > int(args.max_steps):
        rng = np.random.default_rng(0)
        # Prefer hard/mid via weight sampling.
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
        idx = rng.choice(len(pairs), size=int(args.max_steps), replace=False, p=w)
        pairs = [pairs[int(i)] for i in idx]
        weights = [weights[int(i)] for i in idx]
    print(f"[fleet-bc] steps={len(pairs)} maps={len(dumps)}", flush=True)
    if not pairs:
        save_fleet_policy(net, Path(args.out), note="empty_filtered")
        return 0

    opt = Adam(net.parameters(), lr=float(args.lr))
    net.train()
    bs = max(1, int(args.batch))
    for ep in range(int(args.epochs)):
        total_loss = 0.0
        n = 0
        order = np.random.permutation(len(pairs))
        opt.zero_grad()
        accum = 0
        for j in order:
            feats, act = pairs[int(j)]
            x = torch.as_tensor(feats, dtype=torch.float32)
            logits = net.score_pairs(x)
            loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([act]))
            loss = loss * float(weights[int(j)]) / float(bs)
            loss.backward()
            accum += 1
            total_loss += float(loss.item()) * float(bs)
            n += 1
            if accum >= bs:
                opt.step()
                opt.zero_grad()
                accum = 0
        if accum:
            opt.step()
            opt.zero_grad()
        print(
            f"[fleet-bc] epoch={ep+1}/{args.epochs} loss={total_loss/max(1,n):.4f}",
            flush=True,
        )
    path = save_fleet_policy(
        net, Path(args.out), note="bc_filtered_v3", n_steps=len(pairs)
    )
    print(f"[fleet-bc] saved {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
