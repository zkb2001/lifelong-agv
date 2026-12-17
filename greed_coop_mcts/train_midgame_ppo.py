"""Staged dual PPO for StageHorizon — per-Meeting rewards + stage-win teacher.

Each Meeting window gets a dense reward from fleet deltas; PPO updates use
that window's R_stage. Winning windows (vs Meeting trial0) feed AWAC dump.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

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
    make_midgame_policy,
    save_midgame_net,
)
from greed_coop_mcts.paths import CKPT, RESULTS

OUT = RESULTS / "midgame_ppo"
WIN_DIR = RESULTS / "midgame_offline" / "ppo_wins"
DUMP = RESULTS / "midgame_offline" / "dump_filtered.json"
BEST_DUAL = CKPT / "midgame_v4_ppo_best_dual.pt"
FACN = CKPT / "facn_k_v1_2.pt"
FLEET = CKPT / "fleet_assign_v3_best_dual.pt"
HARD120 = RESULTS / "ablation" / "hard120_urgent_idxs.json"
HOLDOUT = RESULTS / "ablation" / "hard_holdout100_idxs.json"
BASE = (
    Path(__file__).resolve().parents[2]
    / "final_version"
    / "greed_coop_mcts"
    / "results"
    / "ablation"
    / "syn10k_urgent.jsonl"
)
if not BASE.is_file():
    BASE = (
        Path(__file__).resolve().parents[3]
        / "final_version"
        / "greed_coop_mcts"
        / "results"
        / "ablation"
        / "syn10k_urgent.jsonl"
    )


def _to_rel(r: dict, base: Optional[dict]) -> float:
    to = float(r.get("urgent_timeout_rate") or 0.0)
    bt = float((base or {}).get("urgent_timeout_rate") or 0.0)
    if bt <= 1e-9 and to <= 1e-9:
        return 0.0
    if bt <= 1e-9:
        return -1.0
    return (bt - to) / bt


def _sim_rel(r: dict, base: Optional[dict]) -> float:
    if not r.get("full100"):
        return -1.0
    bsim = float((base or {}).get("sim") or 0.0)
    sim = float(r.get("sim") or 0.0)
    if bsim <= 0 or sim <= 0:
        return 0.0
    return (bsim - sim) / bsim


def _apply_terminal_dual(
    meeting_log: List[dict],
    *,
    to_rel: float,
    sim_rel: float,
    full100: bool,
) -> List[dict]:
    """Add dual terminal bonus onto the last Meeting window."""
    if not meeting_log:
        return meeting_log
    out = [dict(m) for m in meeting_log]
    last = out[-1]
    r = float(last.get("reward") or 0.0)
    if full100:
        r += 3.0 * float(to_rel) + 1.0 * float(sim_rel)
    # full100 penalty already applied in finalize_episode when not full100
    last["reward"] = float(max(-3.0, min(3.0, r)))
    last["terminal"] = True
    return out


def _run_one(payload: dict) -> dict:
    os.environ["PYTHONHASHSEED"] = str(int(payload.get("seed", 0)))
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_URGENT_PROMOTE"] = "1"
    os.environ["GREED_DOWNGRADE"] = "stagenet"
    os.environ["GREED_ASSIGN_RANK"] = "0"
    os.environ["GREED_PACE"] = "0"
    os.environ["GREED_ASSIGN_PURE"] = "1"
    os.environ["GREED_PURE_CTRL"] = "1"
    os.environ["GREED_PURE_MEET"] = "0"
    os.environ["GREED_PURE_MO_AMP"] = "1.0"
    os.environ.pop("GREED_ASSIGN_AB", None)
    os.environ.pop("GREED_MODE_CTRL", None)
    os.environ["GREED_FACN_CKPT"] = str(payload["facn"])
    os.environ["GREED_ASSIGN_CKPT"] = str(payload["fleet"])
    os.environ["GREED_MIDGAME_H"] = str(payload.get("horizon", 12))
    os.environ["GREED_MIDGAME_DONE_FRAC"] = "0.7"
    os.environ["GREED_MIDGAME_TEMP"] = str(payload.get("temperature", 1.15))
    os.environ["GREED_MIDGAME"] = "1"

    explore = bool(payload.get("explore", True))
    if explore:
        os.environ["GREED_MIDGAME_EXPLORE"] = "1"
    else:
        os.environ.pop("GREED_MIDGAME_EXPLORE", None)
    os.environ["GREED_MIDGAME_RECORD"] = "1"

    import sys

    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)

    from greed_coop_mcts.solve import solve
    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    idx = int(payload["idx"])
    t0 = time.perf_counter()
    err = None
    r: Dict[str, Any] = {}
    steps_out: List[dict] = []
    meeting_log: List[dict] = []
    midgame_pol = None
    try:
        midgame_pol = make_midgame_policy(
            device="cpu",
            explore=bool(explore),
            record=True,
            temperature=float(payload.get("temperature", 1.15)),
            mid_done_frac=0.7,
            state_dict=payload.get("state_dict"),
        )
        meta = load_synth_meta(idx)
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
            midgame_policy=midgame_pol,
            result_tag="mid_ppo_stage",
            downgrade="stagenet",
        )
        r.pop("_midgame_policy", None)
        meeting_log = list(getattr(midgame_pol, "meeting_log", []) or [])
        for s in midgame_pol.rollout.steps:
            if int(getattr(s, "meet_endpoint_id", -1)) < 0:
                continue
            steps_out.append(
                {
                    "grid": np.asarray(s.grid, dtype=np.float16),
                    "agent": np.asarray(s.agent, dtype=np.float32),
                    "cands": np.asarray(s.cands, dtype=np.float32),
                    "mask": np.asarray(s.mask, dtype=np.float32),
                    "endpoint_id": int(s.endpoint_id),
                    "wait_k_id": int(s.wait_k_id),
                    "meet_endpoint_id": int(s.meet_endpoint_id),
                    "meet_wait_k_id": int(getattr(s, "meet_wait_k_id", 0)),
                    "meet_id": int(getattr(s, "meet_id", -1)),
                }
            )
        midgame_pol.rollout.clear()
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    return {
        "idx": idx,
        "explore": explore,
        "err": err,
        "urgent_timeout_rate": float(r.get("urgent_timeout_rate") or 0.0),
        "sim": r.get("sim_time"),
        "valid": bool(r.get("validate_ok")),
        "full100": bool(done >= total and total > 0),
        "done": done,
        "total": total,
        "wall": round(time.perf_counter() - t0, 2),
        "steps": steps_out,
        "n_steps": len(steps_out),
        "meeting_log": meeting_log,
        "n_meets": len(meeting_log),
    }


def _save_steps_npz(steps: List[dict], path: Path) -> int:
    if not steps:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        grids=np.stack([s["grid"] for s in steps]),
        agents=np.stack([s["agent"] for s in steps]),
        cands=np.stack([s["cands"] for s in steps]),
        masks=np.stack([s["mask"] for s in steps]),
        endpoints=np.asarray([s["endpoint_id"] for s in steps], dtype=np.int16),
        wait_ks=np.asarray([s["wait_k_id"] for s in steps], dtype=np.int16),
        meet_endpoints=np.asarray(
            [s["meet_endpoint_id"] for s in steps], dtype=np.int16
        ),
        meet_wait_ks=np.asarray([s["meet_wait_k_id"] for s in steps], dtype=np.int16),
        arch=np.asarray(["mid_v4_stage"]),
    )
    return len(steps)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--maps-per-epoch", type=int, default=5)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--sim", type=int, default=80000)
    ap.add_argument("--wall", type=float, default=90.0)
    ap.add_argument("--temp", type=float, default=1.25)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--set", type=str, default="hard5", choices=["hard5", "hard30", "hard"])
    ap.add_argument("--init", type=str, default=str(MIDGAME_CKPT))
    ap.add_argument("--out", type=str, default=str(BEST_DUAL))
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--stage-eps", type=float, default=0.05)
    ap.add_argument("--max-steps", type=int, default=800)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    WIN_DIR.mkdir(parents=True, exist_ok=True)
    device = (
        args.device
        if str(args.device).startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    print(f"[mid-ppo] device={device} staged=1", flush=True)

    init = Path(args.init)
    net = load_midgame_net(init, device=device) if init.is_file() else None
    if net is None:
        net = StageHorizonNet().to(device)
        print("[mid-ppo] cold StageHorizon", flush=True)
    else:
        print(f"[mid-ppo] init {init}", flush=True)
    opt = Adam(net.parameters(), lr=float(args.lr))

    hold = set()
    if HOLDOUT.is_file():
        hold = set(json.loads(HOLDOUT.read_text(encoding="utf-8"))["idxs"])
    hard120_path = HARD120
    if not hard120_path.is_file():
        hard120_path = (
            Path(__file__).resolve().parents[3]
            / "final_version"
            / "greed_coop_mcts"
            / "results"
            / "ablation"
            / "hard120_urgent_idxs.json"
        )
    if args.set == "hard5":
        pool = [13541, 14613, 18665, 19426, 19431]
    elif hard120_path.is_file():
        pool = json.loads(hard120_path.read_text(encoding="utf-8"))["idxs"]
        if args.set == "hard30":
            pool = pool[:30]
        else:
            pool = [i for i in pool if i not in hold]
    else:
        pool = [13541, 14613, 18665, 19426, 19431]

    base: Dict[int, dict] = {}
    if BASE.is_file():
        want = set(int(i) for i in pool)
        with BASE.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                i = int(rec.get("idx") or -1)
                if i in want:
                    base[i] = rec

    facn = str(FACN if FACN.is_file() else CKPT / "facn_k_v1.pt")
    fleet = str(FLEET if FLEET.is_file() else CKPT / "fleet_assign_v3.pt")

    # trial0: greedy midgame (explore=False) re-run each epoch for on-policy stage baseline.
    hist = []
    best_dual = -1e9
    kept_all: List[dict] = []

    for ep in range(int(args.epochs)):
        rng = np.random.default_rng(4100 + ep)
        n_map = min(int(args.maps_per_epoch), len(pool))
        maps = [int(x) for x in rng.choice(pool, size=n_map, replace=False)]

        sd0 = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        trial0: Dict[int, dict] = {}
        t0_payloads = [
            {
                "idx": i,
                "explore": False,
                "state_dict": sd0,
                "facn": facn,
                "fleet": fleet,
                "sim": int(args.sim),
                "wall": float(args.wall),
                "horizon": int(args.horizon),
                "temperature": 1.0,
                "seed": 5100 + ep * 100 + j,
            }
            for j, i in enumerate(maps)
        ]
        with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            futs = [ex.submit(_run_one, p) for p in t0_payloads]
            for fut in as_completed(futs):
                row = fut.result()
                trial0[int(row["idx"])] = row
                print(
                    f"[mid-ppo] trial0 SYN_{row['idx']} "
                    f"to={row['urgent_timeout_rate']:.3f} "
                    f"meets={row.get('n_meets', 0)} "
                    f"full={int(row['full100'])} err={row.get('err')}",
                    flush=True,
                )

        sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        payloads = [
            {
                "idx": i,
                "explore": True,
                "state_dict": sd,
                "facn": facn,
                "fleet": fleet,
                "sim": int(args.sim),
                "wall": float(args.wall),
                "horizon": int(args.horizon),
                "temperature": float(args.temp),
                "seed": 4100 + ep * 100 + j,
            }
            for j, i in enumerate(maps)
        ]
        rows: List[dict] = []
        with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            futs = [ex.submit(_run_one, p) for p in payloads]
            for fut in as_completed(futs):
                rows.append(fut.result())

        valid_rows = [r for r in rows if not r.get("err")]
        if not valid_rows:
            print(f"[mid-ppo] epoch {ep+1}: no valid rows", flush=True)
            continue

        # Attach stage rewards (+ terminal dual vs rule).
        stage_samples: List[tuple] = []  # (step_dict, R_stage)
        ep_wins = 0
        stage_eps = float(args.stage_eps)

        for r in valid_rows:
            idx = int(r["idx"])
            b = base.get(idx) or {}
            to_rel = _to_rel(r, b)
            sim_rel = _sim_rel(r, b)
            full100 = bool(r.get("full100"))
            mlog = _apply_terminal_dual(
                list(r.get("meeting_log") or []),
                to_rel=to_rel,
                sim_rel=sim_rel,
                full100=full100,
            )
            if not full100:
                for m in mlog:
                    m["reward"] = float(m.get("reward") or 0.0) * 0.25
            reward_by_meet = {
                int(m["meet_id"]): float(m.get("reward") or 0.0) for m in mlog
            }

            g = trial0.get(idx) or {}
            g_log = list(g.get("meeting_log") or [])
            g_by_ord = [float(m.get("reward") or 0.0) for m in g_log]
            g_to = (
                float(g["urgent_timeout_rate"])
                if g.get("full100") and g.get("valid") and not g.get("err")
                else None
            )

            # Stage-win fragments vs trial0 same-order windows.
            win_steps: List[dict] = []
            for s in r.get("steps") or []:
                mid = int(s.get("meet_id", -1))
                if mid < 0 or mid not in reward_by_meet:
                    continue
                Rs = reward_by_meet[mid]
                # Align by meet order index among logged meetings.
                ord_i = next(
                    (
                        i
                        for i, m in enumerate(mlog)
                        if int(m["meet_id"]) == mid
                    ),
                    -1,
                )
                R0 = g_by_ord[ord_i] if 0 <= ord_i < len(g_by_ord) else None
                if R0 is not None and Rs > R0 + stage_eps:
                    win_steps.append(s)
                stage_samples.append((s, Rs))

            # Also keep full traj if beat trial0 timeout.
            if (
                g_to is not None
                and full100
                and bool(r.get("valid"))
                and float(r["urgent_timeout_rate"]) <= g_to + 1e-9
                and int(r.get("n_steps") or 0) > 0
            ):
                if float(r["urgent_timeout_rate"]) < g_to - 1e-9 or to_rel >= 0:
                    win_steps = list(r.get("steps") or [])

            if win_steps:
                if len(win_steps) > int(args.max_steps):
                    rng2 = np.random.default_rng(idx * 19 + ep)
                    pick = rng2.choice(
                        len(win_steps), size=int(args.max_steps), replace=False
                    )
                    win_steps = [win_steps[int(i)] for i in sorted(pick.tolist())]
                out_p = WIN_DIR / f"{idx}_ep{ep+1}.npz"
                n_sp = _save_steps_npz(win_steps, out_p)
                if n_sp > 0:
                    adv_to = (
                        (g_to - float(r["urgent_timeout_rate"]))
                        if g_to is not None
                        else max(0.0, to_rel)
                    )
                    advantage = max(
                        0.05,
                        0.6 * max(0.0, adv_to)
                        + 0.15 * max(0.0, sim_rel)
                        + 0.05,
                    )
                    win = {
                        "idx": idx,
                        "trial": ep + 1,
                        "to": float(r["urgent_timeout_rate"]),
                        "sim": r.get("sim"),
                        "to_rel": round(to_rel, 4),
                        "advantage": round(float(advantage), 4),
                        "n_steps": n_sp,
                        "steps_path": str(out_p),
                        "arch": "mid_v4_stage",
                    }
                    kept_all.append(win)
                    ep_wins += 1

        if not stage_samples:
            print(f"[mid-ppo] epoch {ep+1}: no stage samples", flush=True)
            continue

        # Cap updates per epoch to avoid megabatch overfitting.
        max_upd = int(args.max_steps) * max(1, len(maps))
        if len(stage_samples) > max_upd:
            pick = rng.choice(len(stage_samples), size=max_upd, replace=False)
            stage_samples = [stage_samples[int(i)] for i in pick]

        rewards = np.asarray([rs for _, rs in stage_samples], dtype=np.float64)
        adv_mean = float(rewards.mean())
        adv_std = float(max(0.5, float(rewards.std())))

        net.train()
        total_loss = 0.0
        n_upd = 0
        for s, Rs in stage_samples:
            adv = (float(Rs) - adv_mean) / adv_std
            adv = float(max(-5.0, min(5.0, adv)))
            grid = torch.as_tensor(s["grid"], dtype=torch.float32, device=device)
            agent = torch.as_tensor(s["agent"], dtype=torch.float32, device=device)
            cands = torch.as_tensor(s["cands"], dtype=torch.float32, device=device)
            mask = torch.as_tensor(s["mask"], dtype=torch.float32, device=device)
            ep_logits, wait_logits, _ = net(grid, agent, cands, mask)
            logp_ep = F.log_softmax(ep_logits.squeeze(0), dim=-1)
            logp_wk = F.log_softmax(wait_logits.squeeze(0), dim=-1)
            eid = int(s["endpoint_id"])
            wid = int(s["wait_k_id"])
            if eid < 0 or eid >= N_JOINT_CAND or wid < 0 or wid >= N_WAIT_K:
                continue
            lp = logp_ep[eid] + 0.5 * logp_wk[wid]
            loss = -lp * float(adv)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())
            n_upd += 1

        to_m = float(np.mean([r["urgent_timeout_rate"] for r in valid_rows]))
        full_m = float(np.mean([1.0 if r["full100"] else 0.0 for r in valid_rows]))
        sims = [
            r["sim"]
            for r in valid_rows
            if r.get("sim") is not None and r.get("full100")
        ]
        sim_m = float(np.mean(sims)) if sims else float("nan")
        to_rels = [_to_rel(r, base.get(int(r["idx"]))) for r in valid_rows]
        sim_rels = [
            _sim_rel(r, base.get(int(r["idx"])))
            for r in valid_rows
            if r.get("full100")
        ]
        dual_score = (float(np.mean(to_rels)) if to_rels else -1.0) + (
            0.5 * float(np.mean(sim_rels)) if sim_rels else -0.5
        )
        n_steps_m = float(
            np.mean([int(r.get("n_steps") or 0) for r in valid_rows])
        )
        r_stage_m = float(adv_mean)
        print(
            f"[mid-ppo] ep={ep+1}/{args.epochs} Rstage={r_stage_m:.3f} "
            f"loss={total_loss/max(1,n_upd):.4f} to={to_m:.3f} "
            f"full100={full_m:.2f} sim={sim_m:.0f} n={len(valid_rows)} "
            f"upd={n_upd} steps={n_steps_m:.0f} wins={ep_wins} "
            f"dual~{dual_score:.3f}",
            flush=True,
        )
        hist.append(
            {
                "ep": ep + 1,
                "Rstage": r_stage_m,
                "to": to_m,
                "full100": full_m,
                "sim": sim_m,
                "dual_score": dual_score,
                "upd": n_upd,
                "wins": ep_wins,
            }
        )
        if dual_score > best_dual and full_m >= 0.8:
            best_dual = dual_score
            save_midgame_net(
                net.cpu(),
                Path(args.out),
                note="midgame_ppo_staged_best_dual",
                dual_score=dual_score,
                hist=hist,
            )
            net.to(device)
            print(f"[mid-ppo] best_dual → {args.out}", flush=True)

        by_idx: Dict[int, dict] = {}
        for w in kept_all:
            i = int(w["idx"])
            prev = by_idx.get(i)
            if prev is None or float(w.get("advantage") or 0) >= float(
                prev.get("advantage") or 0
            ):
                by_idx[i] = w
        kept = list(by_idx.values())
        DUMP.parent.mkdir(parents=True, exist_ok=True)
        DUMP.write_text(json.dumps(kept), encoding="utf-8")
        (OUT / f"dump_ep{ep+1}.json").write_text(json.dumps(kept), encoding="utf-8")

    last_p = CKPT / "midgame_v4_ppo_last.pt"
    save_midgame_net(net.cpu(), last_p, note="midgame_ppo_staged_last", hist=hist)
    (OUT / "ppo_hist.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")
    kept_final = json.loads(DUMP.read_text(encoding="utf-8")) if DUMP.is_file() else []
    print(
        f"[mid-ppo] last → {last_p} wins_dump={len(kept_final)} → {DUMP}",
        flush=True,
    )
    return 0 if kept_final else 1


if __name__ == "__main__":
    raise SystemExit(main())
