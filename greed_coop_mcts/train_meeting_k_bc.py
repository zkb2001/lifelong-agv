"""BC FACN absolute-K on Meeting-K oracle dump (lifelong teachers)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

from greed_coop_mcts.facn_net import (
    FACN_CKPT_K_V1_2,
    N_K,
    load_facn,
    save_facn,
)
from greed_coop_mcts.paths import CKPT, RESULTS

DUMP = RESULTS / "meeting_k_offline" / "dump_meeting_k.json"
OUT = CKPT / "facn_k_meet_v1.pt"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=str, default=str(DUMP))
    ap.add_argument("--init", type=str, default=str(FACN_CKPT_K_V1_2))
    ap.add_argument("--out", type=str, default=str(OUT))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    device = args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    dump_path = Path(args.dump)
    if not dump_path.is_file():
        print(f"[meet-k-bc] missing {dump_path}", flush=True)
        return 1

    init = Path(args.init)
    if not init.is_file():
        for alt in (CKPT / "facn_k_v1_2.pt", CKPT / "facn_k_v1_1.pt", CKPT / "facn_k_v1.pt"):
            if alt.is_file():
                init = alt
                break
    net = load_facn(init, device=device)
    if net is None:
        print("[meet-k-bc] no FACN init", flush=True)
        return 1
    # Ensure absolute-K head.
    if int(getattr(net, "n_out", N_K)) != N_K:
        print(
            f"[meet-k-bc] warn n_out={getattr(net, 'n_out', None)} "
            f"(want {N_K}); training anyway",
            flush=True,
        )

    dumps = json.loads(dump_path.read_text(encoding="utf-8"))
    feats_l, y_l = [], []
    for d in dumps:
        p = Path(str(d.get("steps_path") or ""))
        if not p.is_file():
            continue
        blob = np.load(p)
        feats_l.append(blob["feats"].astype(np.float32))
        y_l.append(blob["k_class"].astype(np.int64))
    if not feats_l:
        print("[meet-k-bc] no samples", flush=True)
        return 1
    X = np.concatenate(feats_l, axis=0)
    y = np.concatenate(y_l, axis=0)
    y = np.clip(y, 0, N_K - 1)
    print(
        f"[meet-k-bc] device={device} samples={len(y)} maps={len(dumps)} "
        f"init={init.name}",
        flush=True,
    )

    opt = Adam(net.parameters(), lr=float(args.lr))
    net.train()
    bs = max(1, int(args.batch))
    for ep in range(int(args.epochs)):
        order = np.random.permutation(len(y))
        total = 0.0
        n = 0
        correct = 0
        for start in range(0, len(order), bs):
            bi = order[start : start + bs]
            xb = torch.as_tensor(X[bi], dtype=torch.float32, device=device)
            yb = torch.as_tensor(y[bi], dtype=torch.long, device=device)
            # Pad/truncate feat dim to net.
            fd = int(getattr(net, "feat_dim", xb.shape[-1]))
            if xb.shape[-1] > fd:
                xb = xb[:, :fd]
            elif xb.shape[-1] < fd:
                xb = F.pad(xb, (0, fd - xb.shape[-1]))
            logits = net(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += float(loss.item())
            n += 1
            correct += int((logits.argmax(-1) == yb).sum().item())
        acc = correct / max(1, len(y))
        print(
            f"[meet-k-bc] epoch={ep+1}/{args.epochs} "
            f"loss={total/max(1,n):.4f} acc={acc:.3f}",
            flush=True,
        )

    path = save_facn(
        net.cpu(),
        Path(args.out),
        note="meeting_k_bc_lifelong",
        n_steps=int(len(y)),
        n_maps=len(dumps),
        target="k",
        n_out=N_K,
    )
    print(f"[meet-k-bc] saved {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
