"""BC ModeNet from regime-sweep teacher dump."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

from greed_coop_mcts.mode_net import (
    MODE_CKPT,
    MODE_FEAT_DIM,
    ModeNet,
    N_REGIMES,
    save_mode_net,
)
from greed_coop_mcts.paths import RESULTS

DUMP = RESULTS / "mode_teacher" / "teacher_dump.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=str, default=str(DUMP))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", type=str, default=str(MODE_CKPT))
    args = ap.parse_args()

    dump_path = Path(args.dump)
    if not dump_path.is_file():
        print(f"[mode-bc] missing {dump_path}", flush=True)
        return 1
    rows = json.loads(dump_path.read_text(encoding="utf-8"))
    xs, ys = [], []
    for r in rows:
        feat = np.asarray(r.get("feat") or [], dtype=np.float32)
        if feat.shape != (MODE_FEAT_DIM,):
            continue
        y = int(r.get("regime_id") or 0)
        if y < 0 or y >= N_REGIMES:
            continue
        xs.append(feat)
        ys.append(y)
    if not xs:
        print("[mode-bc] empty feats", flush=True)
        return 1
    X = torch.as_tensor(np.stack(xs), dtype=torch.float32)
    Y = torch.as_tensor(ys, dtype=torch.long)
    print(f"[mode-bc] n={len(ys)} regimes={sorted(set(ys))}", flush=True)

    net = ModeNet()
    opt = Adam(net.parameters(), lr=float(args.lr))
    net.train()
    for ep in range(int(args.epochs)):
        logits = net(X)
        loss = F.cross_entropy(logits, Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        pred = logits.argmax(-1)
        acc = float((pred == Y).float().mean().item())
        print(
            f"[mode-bc] epoch={ep+1}/{args.epochs} loss={float(loss.item()):.4f} acc={acc:.3f}",
            flush=True,
        )
    path = save_mode_net(net, Path(args.out), note="mode_bc", n=len(ys))
    print(f"[mode-bc] saved {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
