"""GPU AWAC/BC on mid_v4 StageHorizon (endpoint + wait_k)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

from greed_coop_mcts.midgame_net import (
    MIDGAME_CKPT,
    N_JOINT_CAND,
    N_WAIT_K,
    StageHorizonNet,
    load_midgame_net,
    save_midgame_net,
)
from greed_coop_mcts.paths import RESULTS

DUMP = RESULTS / "midgame_offline" / "dump_filtered.json"


def _device(name: str) -> str:
    if name.startswith("cuda") and torch.cuda.is_available():
        return name
    return "cpu"


def _load_samples(dumps: list, max_steps: int, awac_temp: float) -> list:
    samples = []
    for d in dumps:
        adv = float(d.get("advantage") or 0.05)
        w = float(np.exp(min(3.0, adv) / max(1e-3, awac_temp)))
        path = str(d.get("steps_path") or "")
        if not path or not Path(path).is_file():
            continue
        blob = np.load(path, allow_pickle=True)
        need = {"grids", "agents", "cands", "masks", "endpoints", "wait_ks"}
        if not need.issubset(set(blob.files)):
            print(f"[mid-awac] skip non-v4 {path}", flush=True)
            continue
        grids = blob["grids"].astype(np.float32)
        agents = blob["agents"].astype(np.float32)
        cands = blob["cands"].astype(np.float32)
        masks = blob["masks"].astype(np.float32)
        eps = blob["endpoints"].astype(np.int64)
        wks = blob["wait_ks"].astype(np.int64)
        meets = (
            blob["meet_endpoints"].astype(np.int64)
            if "meet_endpoints" in blob.files
            else np.ones_like(eps)
        )
        meet_wks = (
            blob["meet_wait_ks"].astype(np.int64)
            if "meet_wait_ks" in blob.files
            else np.zeros_like(wks)
        )
        for k in range(int(eps.shape[0])):
            samples.append(
                (
                    grids[k],
                    agents[k],
                    cands[k],
                    masks[k],
                    eps[k],
                    wks[k],
                    meets[k],
                    meet_wks[k],
                    w,
                )
            )
    if len(samples) > max_steps:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(samples), size=max_steps, replace=False)
        samples = [samples[int(i)] for i in idx]
    return samples


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=str, default=str(DUMP))
    ap.add_argument("--init", type=str, default="")
    ap.add_argument("--out", type=str, default=str(MIDGAME_CKPT))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--awac-temp", type=float, default=1.0)
    ap.add_argument(
        "--kl-coef",
        type=float,
        default=0.15,
        help="KL to Meeting process labels (stage_goal+commit)",
    )
    ap.add_argument("--max-steps", type=int, default=80000)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    device = _device(args.device)
    print(f"[mid-awac] device={device} arch=mid_v4_stage", flush=True)

    dump_path = Path(args.dump)
    if not dump_path.is_file():
        print(f"[mid-awac] missing {dump_path}", flush=True)
        return 1

    init = Path(args.init) if args.init else None
    net = load_midgame_net(init, device=device) if init and init.is_file() else None
    if net is None:
        net = StageHorizonNet().to(device)
        print("[mid-awac] cold mid_v4_stage", flush=True)
    else:
        print(f"[mid-awac] init {init}", flush=True)

    dumps = json.loads(dump_path.read_text(encoding="utf-8"))
    samples = _load_samples(dumps, int(args.max_steps), float(args.awac_temp))
    print(f"[mid-awac] steps={len(samples)} maps={len(dumps)}", flush=True)
    if not samples:
        print("[mid-awac] no v4 samples — re-run dump", flush=True)
        return 1

    opt = Adam(net.parameters(), lr=float(args.lr))
    net.train()
    bs = max(1, int(args.batch))
    kl_coef = float(args.kl_coef)

    for ep in range(int(args.epochs)):
        order = np.random.permutation(len(samples))
        total_awac = 0.0
        total_kl = 0.0
        n = 0
        for start in range(0, len(order), bs):
            batch_i = order[start : start + bs]
            grids = torch.as_tensor(
                np.stack([samples[int(j)][0] for j in batch_i]),
                dtype=torch.float32,
                device=device,
            )
            agents = torch.as_tensor(
                np.stack([samples[int(j)][1] for j in batch_i]),
                dtype=torch.float32,
                device=device,
            )
            cands = torch.as_tensor(
                np.stack([samples[int(j)][2] for j in batch_i]),
                dtype=torch.float32,
                device=device,
            )
            masks = torch.as_tensor(
                np.stack([samples[int(j)][3] for j in batch_i]),
                dtype=torch.float32,
                device=device,
            )
            eps = torch.as_tensor(
                [samples[int(j)][4] for j in batch_i],
                dtype=torch.long,
                device=device,
            )
            wks = torch.as_tensor(
                [samples[int(j)][5] for j in batch_i],
                dtype=torch.long,
                device=device,
            )
            meets = torch.as_tensor(
                [samples[int(j)][6] for j in batch_i],
                dtype=torch.long,
                device=device,
            )
            meet_wks = torch.as_tensor(
                [samples[int(j)][7] for j in batch_i],
                dtype=torch.long,
                device=device,
            )
            weights = torch.as_tensor(
                [samples[int(j)][8] for j in batch_i],
                dtype=torch.float32,
                device=device,
            )
            ep_logits, wait_logits, _pri = net(grids, agents, cands, masks)
            logp_ep = F.log_softmax(ep_logits, dim=-1)
            logp_wk = F.log_softmax(wait_logits, dim=-1)
            nll_ep = -logp_ep.gather(1, eps.unsqueeze(1)).squeeze(1)
            nll_wk = -logp_wk.gather(1, wks.unsqueeze(1)).squeeze(1)
            awac = (weights * (nll_ep + 0.5 * nll_wk)).mean()
            # Soft prior toward Meeting-effective process (shadow StageNet path).
            meet_clamped = meets.clamp(0, N_JOINT_CAND - 1)
            meet_wk_clamped = meet_wks.clamp(0, N_WAIT_K - 1)
            kl = F.nll_loss(logp_ep, meet_clamped) + 0.5 * F.nll_loss(
                logp_wk, meet_wk_clamped
            )
            loss = awac + kl_coef * kl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total_awac += float(awac.item())
            total_kl += float(kl.item())
            n += 1
        print(
            f"[mid-awac] epoch={ep+1}/{args.epochs} "
            f"awac={total_awac/max(1,n):.4f} kl={total_kl/max(1,n):.4f}",
            flush=True,
        )

    path = save_midgame_net(
        net.cpu(),
        Path(args.out),
        note="midgame_awac_v4_stage",
        n_steps=len(samples),
        n_maps=len(dumps),
        awac_temp=float(args.awac_temp),
        kl_coef=kl_coef,
        n_cand=N_JOINT_CAND,
        n_wait_k=N_WAIT_K,
    )
    print(f"[mid-awac] saved {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
