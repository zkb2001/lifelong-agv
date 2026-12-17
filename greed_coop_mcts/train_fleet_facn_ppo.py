"""Joint FleetAssign + FACN PPO, ladder over pure_k > baseline.

For each K in --ks (default 4,8): best-of-K rollouts update both nets with the
same episode dual advantage; then K=1 bench. Keeps best dual ckpt pair.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

from greed_coop_mcts.facn_net import load_facn, save_facn
from greed_coop_mcts.fleet_assign_net import (
    load_fleet_policy,
    make_fleet_net,
    save_fleet_policy,
)
from greed_coop_mcts.paths import CKPT, RESULTS

OUT = RESULTS / "fleet_facn_ppo"
FACN_INIT = CKPT / "facn_k_v1_2.pt"
FLEET_INIT = CKPT / "fleet_assign_v3_best_dual.pt"
HARD120 = Path(__file__).resolve().parent / "results" / "ablation" / "hard120_urgent_idxs.json"
HOLDOUT = Path(__file__).resolve().parent / "results" / "ablation" / "hard_holdout100_idxs.json"
BASE = (
    Path(__file__).resolve().parents[2]
    / "final_version"
    / "greed_coop_mcts"
    / "results"
    / "ablation"
    / "syn10k_urgent.jsonl"
)


def _reward(r: dict, base: Optional[dict]) -> float:
    to = float(r.get("urgent_timeout_rate") or 0.0)
    ot = float(r.get("urgent_avg_overtime") or 0.0)
    sim = float(r.get("sim") or 80000)
    full = bool(r.get("full100"))
    valid = bool(r.get("valid"))
    score = -6.0 * to - 0.0015 * ot - 0.0016 * sim
    score += 2.0 if valid else -3.0
    score += 3.0 if full else -8.0
    if base:
        bto = float(base.get("urgent_timeout_rate") or 0.0)
        bsim = float(base.get("sim") or sim)
        if to > bto + 1e-9:
            score -= 5.0 * (to - bto) * 10.0
        else:
            score += 3.0 * (bto - to) * 10.0
        if full and bsim > 0:
            if sim > bsim * 1.02:
                score -= 10.0 * (sim - bsim) / max(bsim, 1.0)
            else:
                score += 5.0 * max(0.0, bsim - sim) / max(bsim, 1.0)
    return float(score)


def _trial_key(r: dict) -> tuple:
    to = r.get("urgent_timeout_rate")
    ot = r.get("urgent_avg_overtime")
    sim = r.get("sim")
    return (
        0 if r.get("full100") else 1,
        0 if not r.get("err") else 1,
        float(to) if to is not None else 1.0,
        float(sim) if sim is not None else 1e9,
        float(ot) if ot is not None else 1e9,
    )


def _ppo_scores(net, feats: torch.Tensor) -> torch.Tensor:
    try:
        return net.score_pairs(feats, residual_scale=1.0)
    except TypeError:
        return net.score_pairs(feats)


def _run_trial(payload: dict, *, seed: int, explore: bool, temp: float) -> dict:
    os.environ["PYTHONHASHSEED"] = str(int(seed))
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_URGENT_PROMOTE"] = "1"
    os.environ["GREED_DOWNGRADE"] = "stagenet"
    os.environ["GREED_ASSIGN_RANK"] = "0"
    os.environ["GREED_PACE"] = "0"
    os.environ["GREED_ASSIGN_PURE"] = "1"
    os.environ["GREED_PURE_CTRL"] = "1"
    os.environ.setdefault("GREED_PURE_MO_AMP", "1.0")
    os.environ["GREED_PURE_MEET"] = str(payload.get("meet", "0"))
    os.environ.pop("GREED_ASSIGN_ORACLE", None)
    os.environ.pop("GREED_ASSIGN_RL", None)
    os.environ["GREED_FACN_CKPT"] = str(payload["facn_ckpt"])
    os.environ["GREED_FACN_RECORD"] = "1"
    os.environ["GREED_PACK_K_CAP"] = str(payload.get("pack_k_cap", 8))
    if explore:
        os.environ["GREED_FACN_EXPLORE"] = "1"
        os.environ["GREED_FACN_TEMP"] = str(temp)
        os.environ["GREED_ASSIGN_EXPLORE"] = "1"
        os.environ["GREED_ASSIGN_TEMP"] = str(temp)
    else:
        os.environ.pop("GREED_FACN_EXPLORE", None)
        os.environ.pop("GREED_FACN_TEMP", None)
        os.environ.pop("GREED_ASSIGN_EXPLORE", None)
        os.environ.pop("GREED_ASSIGN_TEMP", None)

    import sys

    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)

    from greed_coop_mcts.fleet_assign_net import FleetAssignPolicy, make_fleet_net
    from greed_coop_mcts.solve import solve
    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    net = make_fleet_net(payload.get("arch", "v3"))
    net.load_state_dict(payload["fleet_sd"], strict=False)
    pol = FleetAssignPolicy(
        net,
        device="cpu",
        temperature=float(temp),
        explore=bool(explore),
        record=True,
    )
    idx = int(payload["idx"])
    t0 = time.perf_counter()
    err = None
    r: Dict[str, Any] = {}
    try:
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
            assign_policy=pol,
            result_tag="fleet_facn_ppo",
            downgrade="stagenet",
        )
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"

    fleet_steps = [
        {
            "feats": s.feats.astype(np.float32),
            "action": int(s.action),
            "log_prob": float(s.log_prob),
        }
        for s in pol.rollout.steps
    ]
    facn_ctrl = r.pop("_facn_ctrl", None) if isinstance(r, dict) else None
    facn_steps = []
    if facn_ctrl is not None:
        facn_steps = [
            {
                "feats": s.feats.astype(np.float32),
                "action": int(s.action),
                "log_prob": float(s.log_prob),
            }
            for s in getattr(facn_ctrl, "rollout", []) or []
        ]
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    return {
        "idx": idx,
        "err": err,
        "urgent_timeout_rate": float(r.get("urgent_timeout_rate") or 0.0),
        "urgent_avg_overtime": float(r.get("urgent_avg_overtime") or 0.0),
        "sim": r.get("sim_time"),
        "valid": bool(r.get("validate_ok")),
        "full100": bool(done >= total and total > 0),
        "done": done,
        "total": total,
        "wall": round(time.perf_counter() - t0, 2),
        "fleet_steps": fleet_steps,
        "facn_steps": facn_steps,
    }


def _run_one(payload: dict) -> dict:
    k = max(1, int(payload.get("pure_k") or 1))
    base_seed = int(payload.get("seed", 0))
    trials = [_run_trial(payload, seed=base_seed, explore=False, temp=1.0)]
    for t in range(1, k):
        temp = 1.0 + 0.15 * ((t % 3) + 1)
        trials.append(
            _run_trial(
                payload,
                seed=base_seed + 17 * t + 3,
                explore=True,
                temp=float(temp),
            )
        )
    best = min(trials, key=_trial_key)
    best["pure_k"] = k
    return best


def _dual_proxy(rows: List[dict], base: Dict[int, dict]) -> float:
    to_rels, sim_rels = [], []
    for r in rows:
        b = base.get(int(r["idx"])) or {}
        bt = float(b.get("urgent_timeout_rate") or 0)
        at = float(r["urgent_timeout_rate"])
        if bt > 1e-9:
            to_rels.append((bt - at) / bt)
        bsim = float(b.get("sim") or 0)
        if r.get("full100") and bsim > 0 and r.get("sim") is not None:
            sim_rels.append((bsim - float(r["sim"])) / bsim)
    return (float(np.mean(to_rels)) if to_rels else -1.0) + (
        0.5 * float(np.mean(sim_rels)) if sim_rels else -0.5
    )


def _train_one_k(
    *,
    pure_k: int,
    epochs: int,
    maps_per_epoch: int,
    workers: int,
    wall: float,
    sim: int,
    lr: float,
    pool: List[int],
    base: Dict[int, dict],
    fleet_net: torch.nn.Module,
    facn_net: torch.nn.Module,
    fleet_out: Path,
    facn_out: Path,
    facn_work: Path,
    pack_k_cap: int,
    arch: str,
) -> Tuple[float, List[dict]]:
    opt = Adam(
        list(fleet_net.parameters()) + list(facn_net.parameters()),
        lr=float(lr),
    )
    hist: List[dict] = []
    best_dual = -1e9
    for ep in range(int(epochs)):
        # Persist FACN weights for workers (solve loads via GREED_FACN_CKPT).
        save_facn(facn_net.cpu(), facn_work, note=f"ppo_work_k{pure_k}_ep{ep}")
        facn_net.to("cpu")

        rng = np.random.default_rng(3000 + pure_k * 100 + ep)
        n_map = min(int(maps_per_epoch), len(pool))
        maps = [int(x) for x in rng.choice(pool, size=n_map, replace=False)]
        fleet_sd = {k: v.detach().cpu() for k, v in fleet_net.state_dict().items()}
        payloads = [
            {
                "idx": i,
                "fleet_sd": fleet_sd,
                "arch": arch,
                "facn_ckpt": str(facn_work),
                "sim": int(sim),
                "wall": float(wall),
                "seed": 3000 + pure_k * 1000 + ep * 100 + j,
                "meet": "0",
                "pure_k": int(pure_k),
                "pack_k_cap": int(pack_k_cap),
            }
            for j, i in enumerate(maps)
        ]
        rows: List[dict] = []
        with ProcessPoolExecutor(max_workers=int(workers)) as ex:
            futs = [ex.submit(_run_one, p) for p in payloads]
            for fut in as_completed(futs):
                rows.append(fut.result())

        valid = [r for r in rows if not r.get("err")]
        rewards = [_reward(r, base.get(int(r["idx"]))) for r in valid]
        if not rewards:
            print(f"[ff-ppo] K={pure_k} ep={ep+1}: no valid", flush=True)
            continue
        adv_mean = float(np.mean(rewards))
        adv_std = float(np.std(rewards) + 1e-6)

        fleet_net.train()
        facn_net.train()
        total_loss = 0.0
        n_upd = 0
        n_skip = 0
        for r, rew in zip(valid, rewards):
            b = base.get(int(r["idx"])) or {}
            bsim = float(b.get("sim") or 0)
            asim = float(r["sim"]) if r.get("sim") is not None else 1e9
            bto = float(b.get("urgent_timeout_rate") or 0)
            ato = float(r["urgent_timeout_rate"])
            if (not r.get("full100")) or (bsim > 0 and asim > bsim * 1.02):
                n_skip += 1
                continue
            if ato > bto + 1e-12 and rew >= 0:
                rew = -abs(rew) - 1.0
            adv = (rew - adv_mean) / adv_std

            for s in r.get("fleet_steps") or []:
                feats = torch.as_tensor(s["feats"], dtype=torch.float32)
                logits = _ppo_scores(fleet_net, feats)
                logp = F.log_softmax(logits, dim=0)[int(s["action"])]
                loss = -logp * float(adv)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(fleet_net.parameters()) + list(facn_net.parameters()), 1.0
                )
                opt.step()
                total_loss += float(loss.item())
                n_upd += 1

            for s in r.get("facn_steps") or []:
                feats = torch.as_tensor(s["feats"], dtype=torch.float32).unsqueeze(0)
                logits = facn_net(feats)[0]
                logp = F.log_softmax(logits, dim=0)[int(s["action"])]
                loss = -logp * float(adv)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(fleet_net.parameters()) + list(facn_net.parameters()), 1.0
                )
                opt.step()
                total_loss += float(loss.item())
                n_upd += 1

        dual = _dual_proxy(valid, base)
        to_m = float(np.mean([r["urgent_timeout_rate"] for r in valid]))
        full_m = float(np.mean([1.0 if r["full100"] else 0.0 for r in valid]))
        print(
            f"[ff-ppo] K={pure_k} ep={ep+1}/{epochs} R={adv_mean:.3f} "
            f"loss={total_loss/max(1,n_upd):.4f} to={to_m:.3f} "
            f"full100={full_m:.2f} skip={n_skip} dual~{dual:.3f} "
            f"n_facn={sum(len(r.get('facn_steps') or []) for r in valid)}",
            flush=True,
        )
        hist.append(
            {
                "pure_k": pure_k,
                "ep": ep + 1,
                "R": adv_mean,
                "dual": dual,
                "to": to_m,
                "full100": full_m,
                "skip": n_skip,
            }
        )
        save_fleet_policy(fleet_net, fleet_out, epoch=ep + 1, pure_k=pure_k, hist=hist)
        save_facn(facn_net, facn_out, note=f"ppo_k{pure_k}", epoch=ep + 1)
        if dual > best_dual and full_m >= 0.9:
            best_dual = dual
            save_fleet_policy(
                fleet_net,
                fleet_out.with_name(fleet_out.stem + "_best.pt"),
                note="bok_best",
                dual_score=dual,
            )
            save_facn(
                facn_net,
                facn_out.with_name(facn_out.stem + "_best.pt"),
                note="bok_best",
                dual_score=dual,
            )
            print(f"[ff-ppo] K={pure_k} new best dual~{dual:.3f}", flush=True)
    return best_dual, hist


def _bench(
    fleet_ckpt: Path,
    facn_ckpt: Path,
    tag: str,
    workers: int,
    *,
    pack_k_cap: Optional[int] = None,
    pure_k: int = 1,
) -> dict:
    import subprocess
    import sys

    cmd = [
        sys.executable,
        "-m",
        "greed_coop_mcts.results._bench_ai_vs_baseline",
        "--mode",
        "pure_ctrl",
        "--set",
        "hard5",
        "--pure-k",
        str(max(1, int(pure_k))),
        "--workers",
        str(workers),
        "--fleet-ckpt",
        str(fleet_ckpt),
        "--facn-ckpt",
        str(facn_ckpt),
        "--tag",
        tag,
        "--wall",
        "180",
    ]
    env = os.environ.copy()
    env.pop("GREED_MIDGAME_STAGE_SEARCH", None)
    env.pop("GREED_FACN_RECORD", None)
    env.pop("GREED_FACN_EXPLORE", None)
    if pack_k_cap is None:
        env.pop("GREED_PACK_K_CAP", None)
    else:
        env["GREED_PACK_K_CAP"] = str(int(pack_k_cap))
    print(
        f"[ff-ppo] bench pack_cap={pack_k_cap} pure_k={pure_k}: {' '.join(cmd)}",
        flush=True,
    )
    subprocess.check_call(cmd, cwd=str(Path(__file__).resolve().parents[1]), env=env)
    out = RESULTS / "ablation" / f"ai_pure_ctrl_hard5_{tag}.json"
    if out.is_file():
        return json.loads(out.read_text(encoding="utf-8"))
    return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--baseline-k",
        type=int,
        default=3,
        help="Baseline concurrency pack_k_cap (dense default ≈3)",
    )
    ap.add_argument(
        "--ks",
        type=str,
        default="4,6,8",
        help="Concurrency caps > baseline; PPO+bench each in order",
    )
    ap.add_argument(
        "--pure-k",
        type=int,
        default=2,
        help="Best-of pure_k trials during PPO under each pack cap",
    )
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--maps-per-epoch", type=int, default=5)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--wall", type=float, default=160.0)
    ap.add_argument("--sim", type=int, default=80000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--fleet-init", type=str, default=str(FLEET_INIT))
    ap.add_argument("--facn-init", type=str, default=str(FACN_INIT))
    ap.add_argument("--set", type=str, default="hard5", choices=["hard5", "hard30"])
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    ks = [int(x) for x in str(args.ks).split(",") if x.strip()]
    ks = sorted({k for k in ks if k > int(args.baseline_k)})
    if not ks:
        print("[ff-ppo] no concurrency K > baseline; nothing to do", flush=True)
        return 1

    if args.set == "hard5":
        pool = [13541, 14613, 18665, 19426, 19431]
    else:
        pool = (
            json.loads(HARD120.read_text(encoding="utf-8"))["idxs"][:30]
            if HARD120.is_file()
            else [13541, 14613, 18665, 19426, 19431]
        )
        if HOLDOUT.is_file():
            hold = set(json.loads(HOLDOUT.read_text(encoding="utf-8"))["idxs"])
            pool = [i for i in pool if i not in hold] or pool

    base: Dict[int, dict] = {}
    if BASE.is_file():
        want = set(pool)
        with BASE.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                i = int(rec.get("idx") or -1)
                if i in want:
                    base[i] = rec

    fleet_init = Path(args.fleet_init)
    facn_init = Path(args.facn_init)
    if not facn_init.is_file():
        for alt in (CKPT / "facn_k_v1_3.pt", CKPT / "facn_k_v1_1.pt", CKPT / "facn_k_v1.pt"):
            if alt.is_file():
                facn_init = alt
                break

    fleet_net = load_fleet_policy(fleet_init) if fleet_init.is_file() else make_fleet_net("v3")
    if fleet_net is None:
        fleet_net = make_fleet_net("v3")
    facn_net = load_facn(facn_init, device="cpu")
    if facn_net is None:
        print(f"[ff-ppo] missing FACN init {facn_init}", flush=True)
        return 1
    arch = str(getattr(fleet_net, "arch", "v3"))
    print(
        f"[ff-ppo] concurrency ladder baseline_k={args.baseline_k} → {ks} "
        f"ppo_pure_k={args.pure_k} fleet={fleet_init.name} facn={facn_init.name}",
        flush=True,
    )

    # Baseline: natural pack (no GREED_PACK_K_CAP) + freeze weights.
    base_sum = _bench(
        fleet_init, facn_init, "ff_base_nat", int(args.workers), pack_k_cap=None
    )
    base_to = float(
        base_sum.get("timeout_rel_drop_full") or base_sum.get("timeout_rel_drop") or 0
    )
    base_sim = float(
        base_sum.get("sim_rel_drop_full") or base_sum.get("sim_rel_drop") or 0
    )
    print(
        f"[ff-ppo] baseline natural pack to_rel={base_to:.3f} sim_rel={base_sim:.3f}",
        flush=True,
    )

    ladder_hist = [
        {
            "tag": "base_nat",
            "pack_k_cap": None,
            "to_rel": base_to,
            "sim_rel": base_sim,
        }
    ]
    best_to = base_to
    best_sim = base_sim
    best_tag = "base_nat"
    best_fleet = fleet_init
    best_facn = facn_init
    best_pack: Optional[int] = None

    for cap in ks:
        print(f"\n=== ladder pack_k_cap={cap} (>{args.baseline_k}) ===", flush=True)
        # Also bench freeze@cap before PPO (isolates cap vs PPO).
        freeze_tag = f"ff_freeze_cap{cap}"
        freeze_sum = _bench(
            fleet_init,
            facn_init,
            freeze_tag,
            int(args.workers),
            pack_k_cap=cap,
        )
        freeze_to = float(
            freeze_sum.get("timeout_rel_drop_full")
            or freeze_sum.get("timeout_rel_drop")
            or -1
        )
        freeze_sim = float(
            freeze_sum.get("sim_rel_drop_full") or freeze_sum.get("sim_rel_drop") or 0
        )
        print(
            f"[ff-ppo] freeze@cap={cap} to_rel={freeze_to:.3f} sim_rel={freeze_sim:.3f}",
            flush=True,
        )
        ladder_hist.append(
            {
                "tag": freeze_tag,
                "pack_k_cap": cap,
                "phase": "freeze",
                "to_rel": freeze_to,
                "sim_rel": freeze_sim,
            }
        )
        if freeze_to > best_to + 1e-9 or (
            abs(freeze_to - best_to) <= 1e-9 and freeze_sim > best_sim + 1e-9
        ):
            best_to, best_sim = freeze_to, freeze_sim
            best_tag, best_fleet, best_facn, best_pack = (
                freeze_tag,
                fleet_init,
                facn_init,
                cap,
            )
            print(
                f"[ff-ppo] ★ best so far {best_tag} to_rel={best_to:.3f}",
                flush=True,
            )

        fleet_out = OUT / f"fleet_ppo_cap{cap}.pt"
        facn_out = OUT / f"facn_ppo_cap{cap}.pt"
        facn_work = OUT / f"facn_work_cap{cap}.pt"
        fleet_net = (
            load_fleet_policy(fleet_init) if fleet_init.is_file() else make_fleet_net(arch)
        )
        facn_net = load_facn(facn_init, device="cpu")
        assert facn_net is not None
        _train_one_k(
            pure_k=max(1, int(args.pure_k)),
            epochs=int(args.epochs),
            maps_per_epoch=int(args.maps_per_epoch),
            workers=int(args.workers),
            wall=float(args.wall),
            sim=int(args.sim),
            lr=float(args.lr),
            pool=pool,
            base=base,
            fleet_net=fleet_net,
            facn_net=facn_net,
            fleet_out=fleet_out,
            facn_out=facn_out,
            facn_work=facn_work,
            pack_k_cap=int(cap),
            arch=arch,
        )
        fleet_best = fleet_out.with_name(fleet_out.stem + "_best.pt")
        facn_best = facn_out.with_name(facn_out.stem + "_best.pt")
        if not fleet_best.is_file():
            fleet_best = fleet_out
        if not facn_best.is_file():
            facn_best = facn_out

        tag = f"ff_ppo_cap{cap}"
        summary = _bench(
            fleet_best,
            facn_best,
            tag,
            int(args.workers),
            pack_k_cap=cap,
        )
        to_rel = float(
            summary.get("timeout_rel_drop_full") or summary.get("timeout_rel_drop") or -1
        )
        sim_rel = float(
            summary.get("sim_rel_drop_full") or summary.get("sim_rel_drop") or 0
        )
        print(
            f"[ff-ppo] PPO@cap={cap} to_rel={to_rel:.3f} sim_rel={sim_rel:.3f} "
            f"(freeze was {freeze_to:.3f})",
            flush=True,
        )
        ladder_hist.append(
            {
                "tag": tag,
                "pack_k_cap": cap,
                "phase": "ppo",
                "to_rel": to_rel,
                "sim_rel": sim_rel,
                "fleet": str(fleet_best),
                "facn": str(facn_best),
                "freeze_to_rel": freeze_to,
                "beat_freeze": bool(to_rel > freeze_to + 1e-9),
                "beat_baseline": bool(to_rel > base_to + 1e-9),
            }
        )
        if to_rel > best_to + 1e-9 or (
            abs(to_rel - best_to) <= 1e-9 and sim_rel > best_sim + 1e-9
        ):
            best_to, best_sim = to_rel, sim_rel
            best_tag, best_fleet, best_facn, best_pack = tag, fleet_best, facn_best, cap
            print(
                f"[ff-ppo] ★ new global best {best_tag} to_rel={best_to:.3f}",
                flush=True,
            )

    report = {
        "mode": "concurrency_ladder",
        "baseline_k": int(args.baseline_k),
        "ks": ks,
        "best_tag": best_tag,
        "best_to_rel": best_to,
        "best_sim_rel": best_sim,
        "best_pack_k_cap": best_pack,
        "best_fleet": str(best_fleet),
        "best_facn": str(best_facn),
        "ladder": ladder_hist,
    }
    (OUT / "ladder_report_cap.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        f"[ff-ppo] done best={best_tag} to_rel={best_to:.3f} "
        f"pack_cap={best_pack} fleet={best_fleet} facn={best_facn}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
