"""BC warm-start for ABCtrl from FleetAssign→AB teacher dump."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

from greed_coop_mcts.ab_ctrl_net import AB_CKPT, ABCtrlNet, load_ab_ctrl, save_ab_ctrl
from greed_coop_mcts.paths import RESULTS

DUMP = RESULTS / "ab_teacher" / "teacher_dump_filtered.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=str, default=str(DUMP))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-steps", type=int, default=80000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--init", type=str, default="")
    ap.add_argument("--out", type=str, default=str(AB_CKPT))
    ap.add_argument("--defer-w", type=float, default=0.5)
    args = ap.parse_args()

    dump_path = Path(args.dump)
    if not dump_path.is_file():
        print(f"[ab-bc] missing {dump_path}", flush=True)
        return 1

    init = Path(args.init) if args.init else Path("")
    # Prefer cold ab_v2 — old cold-PPO weights are a bad prior.
    net = load_ab_ctrl(init) if init.is_file() else None
    if net is None:
        net = ABCtrlNet()
        print("[ab-bc] cold ab_v2", flush=True)
    else:
        print(f"[ab-bc] init {init}", flush=True)

    dumps = json.loads(dump_path.read_text(encoding="utf-8"))
    steps = []
    for d in dumps:
        for s in d.get("steps") or []:
            ax = np.asarray(s["agv_x"], dtype=np.float32)
            tx = np.asarray(s["task_x"], dtype=np.float32)
            px = np.asarray(s["pair_x"], dtype=np.float32)
            mask = np.asarray(s["mask"], dtype=bool)
            flat = int(s["pair_flat"])
            if ax.ndim != 2 or tx.ndim != 2 or px.ndim != 3:
                continue
            if mask.size == 0 or flat < 0 or flat >= mask.size:
                continue
            steps.append(
                {
                    "gate_ctx": np.asarray(s["gate_ctx"], dtype=np.float32),
                    "agv_x": ax,
                    "task_x": tx,
                    "pair_x": px,
                    "mask": mask,
                    "defer": int(s["defer"]),
                    "pair_flat": flat,
                }
            )
    if len(steps) > int(args.max_steps):
        rng = np.random.default_rng(0)
        idx = rng.choice(len(steps), size=int(args.max_steps), replace=False)
        steps = [steps[int(i)] for i in idx]
    print(f"[ab-bc] steps={len(steps)} maps={len(dumps)}", flush=True)
    if not steps:
        return 1

    opt = Adam(net.parameters(), lr=float(args.lr))
    net.train()
    bs = max(1, int(args.batch))
    defer_w = float(args.defer_w)
    for ep in range(int(args.epochs)):
        total = 0.0
        n = 0
        n_ok = 0
        order = np.random.permutation(len(steps))
        opt.zero_grad()
        accum = 0
        for j in order:
            s = steps[int(j)]
            gate = torch.as_tensor(s["gate_ctx"], dtype=torch.float32)
            defer_logit, _, _ = net.defer_and_steal(gate)
            d_loss = F.binary_cross_entropy_with_logits(
                defer_logit,
                torch.tensor(float(s["defer"]), dtype=torch.float32),
            )
            ax = torch.as_tensor(s["agv_x"], dtype=torch.float32)
            tx = torch.as_tensor(s["task_x"], dtype=torch.float32)
            px = torch.as_tensor(s["pair_x"], dtype=torch.float32)
            mask = torch.as_tensor(s["mask"], dtype=torch.bool)
            scores = net.scores(ax, tx, px).reshape(-1)
            flat_mask = mask.reshape(-1)
            logits = scores.masked_fill(~flat_mask, -1e9)
            act = int(s["pair_flat"])
            if act < 0 or act >= logits.numel() or not bool(flat_mask[act].item()):
                loss = defer_w * d_loss
            else:
                a_loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([act]))
                loss = defer_w * d_loss + a_loss
                n_ok += 1
            loss = loss / float(bs)
            loss.backward()
            accum += 1
            total += float(loss.item()) * float(bs)
            n += 1
            if accum >= bs:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                accum = 0
        if accum:
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
        print(
            f"[ab-bc] epoch={ep+1}/{args.epochs} loss={total/max(1,n):.4f} "
            f"assign_ok={n_ok}/{n}",
            flush=True,
        )

    path = save_ab_ctrl(
        net,
        Path(args.out),
        note="ab_bc_fleet_teacher",
        n_steps=len(steps),
        n_maps=len(dumps),
    )
    print(f"[ab-bc] saved {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
