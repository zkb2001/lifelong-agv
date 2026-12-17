"""BC SerialNet from heuristic serial ON/OFF dumps (+ optional prior)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

from greed_coop_mcts.fleet_ctrl_obs import CTRL_OBS_DIM
from greed_coop_mcts.paths import RESULTS
from greed_coop_mcts.serial_net import (
    SERIAL_CKPT,
    SerialNet,
    init_serial_prior,
    load_serial,
    save_serial,
)

DUMP_DIR = RESULTS / "serial_teacher"


def _load_steps(dump_dir: Path) -> list[tuple[np.ndarray, int]]:
    pairs: list[tuple[np.ndarray, int]] = []
    if not dump_dir.is_dir():
        return pairs
    for p in sorted(dump_dir.glob("*_serial_rec.json")):
        try:
            blob = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        for s in blob.get("steps") or []:
            obs = np.asarray(s.get("obs"), dtype=np.float32).reshape(-1)
            if obs.shape[0] != CTRL_OBS_DIM:
                continue
            lab = int(s.get("label", 0))
            pairs.append((obs, lab))
    return pairs


def _synth_prior_pairs(n: int = 4000) -> list[tuple[np.ndarray, int]]:
    """Hand-crafted prior: high stall / low rem / watchdog-like → ON."""
    rng = np.random.default_rng(0)
    pairs: list[tuple[np.ndarray, int]] = []
    for _ in range(n):
        x = rng.random(CTRL_OBS_DIM, dtype=np.float32)
        # axes: 1=rem_frac, 6=stall, 7=wall_left, 13=serial_on, 14=ticks_no_prog
        rem = float(x[1])
        stall = float(x[6])
        wall_left = float(x[7])
        no_prog = float(x[14])
        # Positive: late remaining, stall/watchdog, or wall pressure
        want = int(
            (rem < 0.08)  # soft/hard endgame
            or (rem < 0.20 and stall > 0.25)
            or (stall > 0.45 and rem < 0.40)
            or (no_prog > 0.45 and rem < 0.55)
            or (wall_left < 0.25 and rem < 0.45)
            or (stall > 0.7)
        )
        # Negatives denser in early free-flow
        if want == 0 and rng.random() < 0.35:
            x[6] = float(rng.uniform(0.0, 0.15))
            x[14] = float(rng.uniform(0.0, 0.1))
            x[1] = float(rng.uniform(0.45, 1.0))
            x[7] = float(rng.uniform(0.5, 1.0))
        if want == 1:
            if rem >= 0.08:
                x[6] = float(rng.uniform(0.35, 1.0))
                x[14] = float(rng.uniform(0.35, 1.0))
            x[1] = float(rng.uniform(0.0, 0.35))
        pairs.append((x, want))
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", type=str, default=str(DUMP_DIR))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--synth", type=int, default=4000, help="synth prior pairs")
    ap.add_argument("--out", type=str, default=str(SERIAL_CKPT))
    ap.add_argument("--init", type=str, default="")
    args = ap.parse_args()

    pairs = _load_steps(Path(args.dump_dir))
    n_dump = len(pairs)
    if int(args.synth) > 0:
        pairs = pairs + _synth_prior_pairs(int(args.synth))
    print(f"[serial-bc] dump={n_dump} total={len(pairs)}", flush=True)

    init = Path(args.init) if args.init else Path("")
    net = load_serial(init) if init.is_file() else None
    if net is None:
        net = SerialNet()
        init_serial_prior(net)
        print("[serial-bc] cold SerialNet + prior bias", flush=True)
    else:
        print(f"[serial-bc] init {init}", flush=True)

    if not pairs:
        save_serial(net, Path(args.out), note="prior_only")
        print(f"[serial-bc] saved prior-only {args.out}", flush=True)
        return 0

    X = torch.as_tensor(np.stack([p[0] for p in pairs]), dtype=torch.float32)
    Y = torch.as_tensor([p[1] for p in pairs], dtype=torch.float32)
    # class balance weight
    pos = float(Y.sum().item())
    neg = float(len(Y) - pos)
    pos_w = (neg / max(1.0, pos)) if pos > 0 else 1.0

    opt = Adam(net.parameters(), lr=float(args.lr))
    net.train()
    bs = int(args.batch)
    n = len(pairs)
    for ep in range(int(args.epochs)):
        order = np.random.permutation(n)
        total_loss = 0.0
        n_batches = 0
        for i in range(0, n, bs):
            idx = order[i : i + bs]
            xb = X[idx]
            yb = Y[idx]
            on_logit, _lead = net(xb)
            w = torch.where(yb > 0.5, torch.full_like(yb, pos_w), torch.ones_like(yb))
            loss = F.binary_cross_entropy_with_logits(on_logit, yb, weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            n_batches += 1
        print(
            f"[serial-bc] epoch={ep+1}/{args.epochs} "
            f"loss={total_loss/max(1,n_batches):.4f}",
            flush=True,
        )

    # quick hold accuracy
    net.eval()
    with torch.no_grad():
        logit, _ = net(X)
        pred = (torch.sigmoid(logit) >= 0.5).float()
        acc = float((pred == Y).float().mean().item())
        pos_acc = float((pred[Y > 0.5] == 1).float().mean().item()) if pos > 0 else 0.0
    save_serial(
        net,
        Path(args.out),
        note="serial_bc",
        n_dump=n_dump,
        n_total=len(pairs),
        acc=acc,
        pos_acc=pos_acc,
    )
    print(
        f"[serial-bc] saved {args.out} acc={acc:.3f} pos_acc={pos_acc:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
