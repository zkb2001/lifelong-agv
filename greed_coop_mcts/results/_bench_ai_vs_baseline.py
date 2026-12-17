"""Rule vs Oracle vs Pure FleetAssign / ModeNet / (legacy AB) benches.

Supports hard_holdout / syn1000 / tier150. Deploy eval is always single-trial (K=1).
Dual-20: timeout_rel>=0.20 AND sim_rel>=0 on paired full100 (plan freeze).
Active dual path: mode_ctrl (PureCtrl + ModeNet regimes). AB abandoned.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "greed_coop_mcts" / "results" / "ablation"
BASE_JSONL = (
    Path(__file__).resolve().parents[3]
    / "final_version"
    / "greed_coop_mcts"
    / "results"
    / "ablation"
    / "syn10k_urgent.jsonl"
)
HARD120 = OUT / "hard120_urgent_idxs.json"
if not HARD120.is_file():
    HARD120 = (
        Path(__file__).resolve().parents[3]
        / "final_version"
        / "greed_coop_mcts"
        / "results"
        / "ablation"
        / "hard120_urgent_idxs.json"
    )
HOLDOUT100 = OUT / "hard_holdout100_idxs.json"
SYN1000 = OUT / "syn1000_train_idxs.json"
TIER150 = OUT / "syn1000_tier150_idxs.json"
CKPT = ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1_2.pt"
IL_CKPT = ROOT / "greed_coop_mcts" / "checkpoints" / "assign_il_v1.pt"
FLEET_CKPT = ROOT / "greed_coop_mcts" / "checkpoints" / "fleet_assign_v1.pt"
FLEET_CKPT_V0 = ROOT / "greed_coop_mcts" / "checkpoints" / "fleet_assign_v0.pt"
FLEET_CKPT_V2 = ROOT / "greed_coop_mcts" / "checkpoints" / "fleet_assign_v2.pt"
FLEET_CKPT_V3 = ROOT / "greed_coop_mcts" / "checkpoints" / "fleet_assign_v3.pt"
FLEET_CKPT_V3_BEST = ROOT / "greed_coop_mcts" / "checkpoints" / "fleet_assign_v3_best_dual.pt"
FLEET_CKPT_V3_GATES = ROOT / "greed_coop_mcts" / "checkpoints" / "fleet_assign_v3_gates.pt"
FLEET_SYN1K = ROOT / "greed_coop_mcts" / "checkpoints" / "fleet_assign_v2_syn1k.pt"
HARD5 = [13541, 14613, 18665, 19426, 19431]


def _trial_key(r: dict) -> tuple:
    """Prefer full100, then lower timeout/overtime/sim.

    Note: do not use ``x or default`` — timeout/overtime of 0.0 is valid and
    must beat explore trials with positive timeouts (0.0 is falsy in Python).
    """
    to = r.get("urgent_timeout_rate")
    ot = r.get("urgent_avg_overtime")
    sim = r.get("sim")
    # Dual KPI: after timeout, prefer leaner sim before overtime.
    return (
        0 if r.get("full100") else 1,
        0 if r.get("ok") and not r.get("err") else 1,
        float(to) if to is not None else 1.0,
        float(sim) if sim is not None else 1e9,
        float(ot) if ot is not None else 1e9,
    )


def _run_single(payload: dict, *, seed: int, explore: bool, temp: float) -> dict:
    os.environ["PYTHONHASHSEED"] = str(int(seed))
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_URGENT_PROMOTE"] = "1"
    os.environ["GREED_DOWNGRADE"] = "stagenet"
    os.environ["GREED_FACN_CKPT"] = str(payload["ckpt"])
    os.environ.pop("GREED_ASSIGN_RL", None)
    os.environ.pop("GREED_ASSIGN_ORACLE", None)
    os.environ.pop("GREED_ASSIGN_PURE", None)
    os.environ.pop("GREED_ASSIGN_AB", None)
    os.environ.pop("GREED_ASSIGN_CKPT", None)
    os.environ.pop("GREED_PURE_CTRL", None)
    os.environ.pop("GREED_MODE_CTRL", None)
    os.environ.pop("GREED_MODE_CKPT", None)
    os.environ.pop("GREED_MODE_ID", None)
    os.environ.pop("GREED_MIDGAME", None)
    os.environ.pop("GREED_MIDGAME_CKPT", None)
    os.environ.pop("GREED_MIDGAME_EXPLORE", None)
    os.environ.pop("GREED_MIDGAME_RECORD", None)
    os.environ.pop("GREED_MIDGAME_STAGE_SEARCH", None)
    os.environ.pop("GREED_MIDGAME_STAGE_K", None)
    os.environ.pop("GREED_SERIAL_CKPT", None)
    os.environ.pop("GREED_SERIAL_RECORD", None)
    mode = str(payload["mode"])
    if mode in ("pure", "pure_ctrl", "ab_ctrl", "mode_ctrl", "midgame"):
        os.environ["GREED_ASSIGN_RANK"] = "0"
        os.environ.setdefault("GREED_PURE_MEET", "0")
    else:
        os.environ["GREED_ASSIGN_RANK"] = "1"
    os.environ["GREED_PACE"] = "0"
    if mode == "oracle":
        os.environ["GREED_ASSIGN_ORACLE"] = "1"
    elif mode == "ab_ctrl":
        # Legacy / abandoned dual path — kept for regression only.
        os.environ["GREED_ASSIGN_AB"] = "1"
        os.environ["GREED_ASSIGN_CKPT"] = str(
            payload.get("fleet_ckpt") or payload.get("ab_ckpt") or ""
        )
        if explore:
            os.environ["GREED_ASSIGN_EXPLORE"] = "1"
            os.environ["GREED_ASSIGN_TEMP"] = str(temp)
        else:
            os.environ.pop("GREED_ASSIGN_EXPLORE", None)
            os.environ.pop("GREED_ASSIGN_TEMP", None)
    elif mode in ("pure", "pure_ctrl", "mode_ctrl", "midgame"):
        os.environ["GREED_ASSIGN_PURE"] = "1"
        os.environ["GREED_ASSIGN_CKPT"] = str(
            payload.get("fleet_ckpt") or payload.get("il_ckpt") or ""
        )
        if mode in ("pure_ctrl", "mode_ctrl", "midgame") or payload.get("pure_ctrl"):
            os.environ["GREED_PURE_CTRL"] = "1"
            os.environ.setdefault("GREED_PURE_MO_AMP", "1.0")
            os.environ.setdefault(
                "GREED_PURE_MO_BASE", os.environ.get("GREED_PURE_MO_AMP", "1.0")
            )
            if payload.get("serial_ckpt"):
                os.environ["GREED_SERIAL_CKPT"] = str(payload["serial_ckpt"])
            if payload.get("force_stage"):
                os.environ["GREED_PURE_FORCE_STAGE"] = "1"
                dg = str(os.environ.get("GREED_DOWNGRADE", "") or "")
                parts = [
                    p
                    for p in dg.split(",")
                    if p.strip() and p.strip() != "stagenet"
                ]
                os.environ["GREED_DOWNGRADE"] = ",".join(parts)
            else:
                os.environ.pop("GREED_PURE_FORCE_STAGE", None)
        if mode == "mode_ctrl":
            os.environ["GREED_MODE_CTRL"] = "1"
            if payload.get("mode_ckpt"):
                os.environ["GREED_MODE_CKPT"] = str(payload["mode_ckpt"])
        if mode == "midgame":
            os.environ["GREED_MIDGAME"] = "1"
            if payload.get("midgame_ckpt"):
                os.environ["GREED_MIDGAME_CKPT"] = str(payload["midgame_ckpt"])
            os.environ.pop("GREED_MIDGAME_EXPLORE", None)
            os.environ.pop("GREED_MIDGAME_RECORD", None)
            os.environ["GREED_MIDGAME_RULE_BIAS"] = "1.0"
            os.environ["GREED_MIDGAME_DONE_FRAC"] = "1.01"
        if explore and mode != "midgame":
            os.environ["GREED_ASSIGN_EXPLORE"] = "1"
            os.environ["GREED_ASSIGN_TEMP"] = str(temp)
        else:
            os.environ.pop("GREED_ASSIGN_EXPLORE", None)
            os.environ.pop("GREED_ASSIGN_TEMP", None)
        os.environ.pop("GREED_PURE_STEP_K", None)
    elif mode == "net":
        os.environ["GREED_ASSIGN_RL"] = "1"
        os.environ["GREED_ASSIGN_CKPT"] = str(payload["il_ckpt"])
        os.environ["GREED_ASSIGN_RULE_BLEND"] = "0"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from greed_coop_mcts.solve import solve
    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    idx = int(payload["idx"])
    t0 = time.perf_counter()
    err = None
    r = {}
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
            result_tag=f"ai_{mode}",
        )
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    return {
        "idx": idx,
        "mode": mode,
        "done": done,
        "total": total,
        "sim": r.get("sim_time"),
        "wall": round(time.perf_counter() - t0, 2),
        "valid": bool(r.get("validate_ok")) if r else False,
        "full100": bool(done >= total and total > 0),
        "n_urgent": int(r.get("n_urgent") or 0),
        "n_urgent_timeout": int(r.get("n_urgent_timeout") or 0),
        "urgent_timeout_rate": float(r.get("urgent_timeout_rate") or 0.0),
        "urgent_avg_overtime": float(r.get("urgent_avg_overtime") or 0.0),
        "n_urgent_steal": int(r.get("n_urgent_steal") or 0),
        "ok": err is None,
        "err": err,
        "k_trial": int(payload.get("_trial", 0)),
    }


def _run_one(payload: dict) -> dict:
    """K-trial select: 1 greedy + (K-1) explore; keep best by ``_trial_key``."""
    k = max(1, int(payload.get("pure_k") or 1))
    trials = []
    p0 = dict(payload)
    p0["_trial"] = 0
    trials.append(
        _run_single(p0, seed=int(payload["idx"]) * 100, explore=False, temp=1.0)
    )
    for t in range(1, k):
        pt = dict(payload)
        pt["_trial"] = t
        # Mild temp so explore stays near lex; K provides diversity via seed.
        temp = 1.0 + 0.15 * ((t % 3) + 1)
        trials.append(
            _run_single(
                pt,
                seed=int(payload["idx"]) * 100 + 17 * t + 3,
                explore=True,
                temp=float(temp),
            )
        )
    best = min(trials, key=_trial_key)
    best["pure_k"] = k
    best["k_n_trials"] = len(trials)
    best["fleet_ckpt_used"] = str(payload.get("fleet_ckpt") or "")
    return best


def _load_baseline(idxs: list[int]) -> dict[int, dict]:
    want = set(idxs)
    out: dict[int, dict] = {}
    if not BASE_JSONL.is_file():
        return out
    with BASE_JSONL.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            i = int(rec.get("idx") or -1)
            if i in want:
                out[i] = rec
    return out


def _summarize(rows: list[dict], base: dict[int, dict]) -> dict:
    ok = [r for r in rows if r.get("ok")]
    to = [float(r["urgent_timeout_rate"]) for r in ok]
    ot = [float(r["urgent_avg_overtime"]) for r in ok]
    sims = [
        float(r["sim"])
        for r in ok
        if r.get("full100") and r.get("sim") is not None
    ]
    to_old = [
        float(base[int(r["idx"])].get("urgent_timeout_rate") or 0)
        for r in ok
        if int(r["idx"]) in base
    ]
    ot_old = [
        float(base[int(r["idx"])].get("urgent_avg_overtime") or 0)
        for r in ok
        if int(r["idx"]) in base
    ]
    sim_old = [
        float(base[int(r["idx"])]["sim"])
        for r in ok
        if int(r["idx"]) in base
        and r.get("full100")
        and base[int(r["idx"])].get("full100")
        and base[int(r["idx"])].get("sim") is not None
    ]
    mean_to = sum(to) / max(1, len(to))
    mean_old = sum(to_old) / max(1, len(to_old))
    mean_ot = sum(ot) / max(1, len(ot))
    mean_ot_old = sum(ot_old) / max(1, len(ot_old))
    mean_sim = sum(sims) / max(1, len(sims)) if sims else None
    mean_sim_old = sum(sim_old) / max(1, len(sim_old)) if sim_old else None
    rel = (mean_old - mean_to) / mean_old if mean_old > 1e-9 else 0.0
    rel_ot = (
        (mean_ot_old - mean_ot) / mean_ot_old if mean_ot_old > 1e-9 else 0.0
    )
    rel_sim = (
        (mean_sim_old - mean_sim) / mean_sim_old
        if mean_sim is not None and mean_sim_old and mean_sim_old > 1e-9
        else None
    )
    full100 = sum(1 for r in ok if r.get("full100")) / max(1, len(ok))
    full_old = [
        1.0 if base[int(r["idx"])].get("full100") else 0.0
        for r in ok
        if int(r["idx"]) in base
    ]
    both_full = [
        r
        for r in ok
        if r.get("full100")
        and int(r["idx"]) in base
        and base[int(r["idx"])].get("full100")
    ]
    to_f = [float(r["urgent_timeout_rate"]) for r in both_full]
    to_f_old = [
        float(base[int(r["idx"])].get("urgent_timeout_rate") or 0) for r in both_full
    ]
    ot_f = [float(r["urgent_avg_overtime"]) for r in both_full]
    ot_f_old = [
        float(base[int(r["idx"])].get("urgent_avg_overtime") or 0) for r in both_full
    ]
    sim_f = [
        float(r["sim"])
        for r in both_full
        if r.get("sim") is not None and base[int(r["idx"])].get("sim") is not None
    ]
    sim_f_old = [
        float(base[int(r["idx"])]["sim"])
        for r in both_full
        if r.get("sim") is not None and base[int(r["idx"])].get("sim") is not None
    ]
    m = lambda xs: sum(xs) / len(xs) if xs else None
    rel_f = (
        (m(to_f_old) - m(to_f)) / m(to_f_old)
        if to_f and to_f_old and m(to_f_old) and m(to_f_old) > 1e-9
        else None
    )
    rel_ot_f = (
        (m(ot_f_old) - m(ot_f)) / m(ot_f_old)
        if ot_f and ot_f_old and m(ot_f_old) and m(ot_f_old) > 1e-9
        else None
    )
    rel_sim_f = (
        (m(sim_f_old) - m(sim_f)) / m(sim_f_old)
        if sim_f and sim_f_old and m(sim_f_old) and m(sim_f_old) > 1e-9
        else None
    )
    # Per-map dual fractions (sim not worse).
    dual10_n = dual20_n = 0
    for r in both_full:
        b = base[int(r["idx"])]
        bt = float(b.get("urgent_timeout_rate") or 0)
        at = float(r["urgent_timeout_rate"])
        bsim = float(b.get("sim") or 0)
        asim = float(r["sim"]) if r.get("sim") is not None else None
        if bt <= 1e-9:
            to_rel = 0.0 if at <= 1e-9 else -1.0
        else:
            to_rel = (bt - at) / bt
        sim_ok = asim is not None and bsim > 0 and asim <= bsim * 1.0000001
        if to_rel >= 0.10 and sim_ok:
            dual10_n += 1
        if to_rel >= 0.20 and sim_ok:
            dual20_n += 1
    n_both = max(1, len(both_full))
    wall_hits = sum(1 for r in ok if float(r.get("wall") or 0) >= 179.5)
    return {
        "n": len(rows),
        "n_ok": len(ok),
        "timeout_mean": round(mean_to, 6),
        "timeout_mean_old": round(mean_old, 6),
        "timeout_rel_drop": round(rel, 6),
        "overtime_mean": round(mean_ot, 3),
        "overtime_mean_old": round(mean_ot_old, 3),
        "overtime_rel_drop": round(rel_ot, 6),
        "full100_rate": round(full100, 6),
        "full100_rate_old": round(
            sum(full_old) / max(1, len(full_old)), 6
        )
        if full_old
        else None,
        "avg_sim_full": round(mean_sim, 2) if mean_sim is not None else None,
        "avg_sim_full_old": round(mean_sim_old, 2) if mean_sim_old else None,
        "sim_rel_drop": round(rel_sim, 6) if rel_sim is not None else None,
        "n_full100_paired": len(both_full),
        "timeout_mean_full": round(m(to_f), 6) if to_f else None,
        "timeout_rel_drop_full": round(rel_f, 6) if rel_f is not None else None,
        "overtime_mean_full": round(m(ot_f), 3) if ot_f else None,
        "overtime_rel_drop_full": round(rel_ot_f, 6) if rel_ot_f is not None else None,
        "sim_rel_drop_full": round(rel_sim_f, 6) if rel_sim_f is not None else None,
        "wall_hits": int(wall_hits),
        "sum_steal": int(sum(int(r.get("n_urgent_steal") or 0) for r in rows)),
        "dual10_map_frac": round(dual10_n / n_both, 6),
        "dual20_map_frac": round(dual20_n / n_both, 6),
        "hit_20pct": bool(rel >= 0.20),
        # Plan freeze: dual-20 = to>=20% AND sim not worse (>=0).
        "hit_dual_20pct": bool(
            rel >= 0.20 and rel_sim is not None and rel_sim >= 0.0
        ),
        "hit_dual_10pct_full": bool(
            rel_f is not None
            and rel_sim_f is not None
            and rel_f >= 0.10
            and rel_sim_f >= 0.0
        ),
        "hit_dual_20pct_full": bool(
            rel_f is not None
            and rel_sim_f is not None
            and rel_f >= 0.20
            and rel_sim_f >= 0.0
        ),
        "rows": rows,
    }


def _resolve_fleet(explicit: str) -> Path:
    if explicit:
        return Path(explicit)
    dual20 = ROOT / "greed_coop_mcts" / "checkpoints" / "fleet_assign_v3_dual20.pt"
    for p in (
        dual20,
        FLEET_CKPT_V3_BEST,
        FLEET_CKPT_V3_GATES,
        FLEET_CKPT_V3,
        FLEET_SYN1K,
        FLEET_CKPT_V2,
        FLEET_CKPT,
        FLEET_CKPT_V0,
    ):
        if p.is_file():
            return p
    return FLEET_CKPT_V2


def _load_idxs(set_name: str) -> list[int]:
    if set_name == "hard5":
        return list(HARD5)
    if set_name == "syn10k":
        idxs = []
        seen = set()
        if BASE_JSONL.is_file():
            with BASE_JSONL.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    i = int(json.loads(line).get("idx") or -1)
                    if i >= 0 and i not in seen:
                        seen.add(i)
                        idxs.append(i)
        return idxs
    path_map = {
        "hard120": HARD120,
        "hard30": HARD120,
        "hard_holdout": HOLDOUT100,
        "hard_holdout100": HOLDOUT100,
        "syn1000": SYN1000,
        "syn1000_tier150": TIER150,
        "tier150": TIER150,
    }
    p = path_map.get(set_name)
    if p and p.is_file():
        blob = json.loads(p.read_text(encoding="utf-8"))
        idxs = [int(i) for i in blob["idxs"]]
        if set_name == "hard30":
            return idxs[:30]
        return idxs
    if set_name == "hard30" and HARD120.is_file():
        return json.loads(HARD120.read_text(encoding="utf-8"))["idxs"][:30]
    return list(HARD5)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        type=str,
        default="oracle",
        choices=[
            "rule",
            "oracle",
            "net",
            "pure",
            "pure_ctrl",
            "mode_ctrl",
            "ab_ctrl",
            "midgame",
        ],
    )
    ap.add_argument(
        "--mode-ckpt",
        type=str,
        default="",
        help="ModeNet ckpt for --mode mode_ctrl",
    )
    ap.add_argument(
        "--midgame-ckpt",
        type=str,
        default="",
        help="StageHorizon ckpt for --mode midgame",
    )
    ap.add_argument("--serial-ckpt", type=str, default="")
    ap.add_argument(
        "--pure-ctrl",
        action="store_true",
        help="Enable GREED_PURE_CTRL even under --mode pure",
    )
    ap.add_argument(
        "--force-stage",
        action="store_true",
        help="GREED_PURE_FORCE_STAGE=1 (Phase 3 StageNet force)",
    )
    ap.add_argument(
        "--set",
        type=str,
        default="hard5",
        choices=[
            "hard5",
            "hard120",
            "hard30",
            "hard_holdout",
            "hard_holdout100",
            "syn1000",
            "syn1000_tier150",
            "tier150",
            "syn10k",
        ],
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sim", type=int, default=80000)
    ap.add_argument("--wall", type=float, default=180.0)
    ap.add_argument("--fleet-ckpt", type=str, default="")
    ap.add_argument(
        "--facn-ckpt",
        type=str,
        default="",
        help="Override FACN ckpt (default: facn_k_dual_v1 under pure_ctrl if present)",
    )
    ap.add_argument("--tag", type=str, default="", help="Output filename tag suffix")
    ap.add_argument(
        "--pure-k",
        type=int,
        default=1,
        help="Concurrent episode trials (1 greedy + K-1 explore); pick best",
    )
    args = ap.parse_args()

    idxs = sorted(set(_load_idxs(args.set)))
    dual_facn = ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_dual_v1.pt"
    if args.facn_ckpt:
        ckpt = Path(args.facn_ckpt)
    elif args.mode in ("pure_ctrl", "mode_ctrl", "midgame") and dual_facn.is_file():
        ckpt = dual_facn
    else:
        ckpt = CKPT if CKPT.is_file() else ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1.pt"
    if args.mode == "ab_ctrl" and not args.fleet_ckpt:
        ab_ck = ROOT / "greed_coop_mcts" / "checkpoints" / "ab_ctrl_v1.pt"
        fleet = ab_ck if ab_ck.is_file() else ab_ck
    else:
        fleet = _resolve_fleet(args.fleet_ckpt)
    mode_ckpt = Path(args.mode_ckpt) if args.mode_ckpt else (
        ROOT / "greed_coop_mcts" / "checkpoints" / "mode_ctrl_v1.pt"
    )
    midgame_ckpt = Path(args.midgame_ckpt) if args.midgame_ckpt else (
        ROOT / "greed_coop_mcts" / "checkpoints" / "midgame_v4_stage.pt"
    )
    base = _load_baseline(idxs)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = args.tag or ""
    set_label = args.set
    suffix = f"_{tag}" if tag else ""
    jsonl_path = OUT / f"ai_{args.mode}_{set_label}{suffix}.jsonl"
    done_ids: set[int] = set()
    rows = []
    if args.set == "syn10k" and jsonl_path.is_file():
        with jsonl_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("ok") and not rec.get("err"):
                    done_ids.add(int(rec["idx"]))
                    rows.append(rec)
    serial_ckpt = Path(args.serial_ckpt) if args.serial_ckpt else (
        ROOT / "greed_coop_mcts" / "checkpoints" / "serial_net_v1.pt"
    )
    payloads = [
        {
            "idx": i,
            "mode": args.mode,
            "ckpt": str(ckpt),
            "il_ckpt": str(IL_CKPT),
            "fleet_ckpt": str(fleet),
            "sim": int(args.sim),
            "wall": float(args.wall),
            "pure_k": max(1, int(args.pure_k)),
            "pure_ctrl": bool(
                args.pure_ctrl
                or args.mode in ("pure_ctrl", "mode_ctrl", "midgame")
            ),
            "force_stage": bool(args.force_stage),
            "serial_ckpt": str(serial_ckpt),
            "mode_ckpt": str(mode_ckpt),
            "midgame_ckpt": str(midgame_ckpt),
        }
        for i in idxs
    ]
    todo = [p for p in payloads if int(p["idx"]) not in done_ids]
    print(
        f"[ai-ab] mode={args.mode} set={args.set} "
        f"fleet={fleet.name} pure_ctrl={int(bool(args.pure_ctrl or args.mode in ('pure_ctrl', 'mode_ctrl')))} "
        f"mode_net={mode_ckpt.name if args.mode == 'mode_ctrl' else '-'} "
        f"n={len(payloads)} done={len(done_ids)} "
        f"todo={len(todo)} workers={args.workers}",
        flush=True,
    )
    jsonl_f = jsonl_path.open("a", encoding="utf-8") if args.set == "syn10k" else None
    try:
        with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            futs = {ex.submit(_run_one, p): p["idx"] for p in todo}
            n_new = 0
            for fut in as_completed(futs):
                r = fut.result()
                rows.append(r)
                n_new += 1
                if jsonl_f is not None:
                    jsonl_f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    if n_new % 20 == 0:
                        jsonl_f.flush()
                b = base.get(int(r["idx"]), {})
                if (
                    args.set != "syn10k"
                    or n_new % 50 == 0
                    or r.get("err")
                    or not r.get("full100")
                ):
                    print(
                        f"  SYN_{r['idx']}: to={r['urgent_timeout_rate']:.3f}"
                        f" (was {float(b.get('urgent_timeout_rate') or 0):.3f})"
                        f" sim={r.get('sim')} steal={r['n_urgent_steal']} wall={r['wall']}s"
                        f" progress={len(rows)}/{len(payloads)}"
                        + (f" ERR={r['err']}" if r.get("err") else ""),
                        flush=True,
                    )
    finally:
        if jsonl_f is not None:
            jsonl_f.flush()
            jsonl_f.close()
    summary = _summarize(rows, base)
    summary["mode"] = args.mode
    summary["set"] = args.set
    summary["pure_k"] = max(1, int(args.pure_k))
    summary["fleet_ckpt"] = str(fleet)
    if args.set == "syn10k":
        summary.pop("rows", None)
    outp = OUT / f"ai_{args.mode}_{set_label}{suffix}.json"
    outp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[ai-ab] to={summary['timeout_mean']:.4f} old={summary['timeout_mean_old']:.4f} "
        f"rel={summary['timeout_rel_drop']:.3f} ot={summary['overtime_mean']:.1f} "
        f"(rel={summary.get('overtime_rel_drop')}) full100={summary['full100_rate']:.3f} "
        f"sim={summary['avg_sim_full']} (rel={summary.get('sim_rel_drop')}) "
        f"wall={summary.get('wall_hits')} "
        f"full_subset n={summary.get('n_full100_paired')} "
        f"to_rel={summary.get('timeout_rel_drop_full')} "
        f"ot_rel={summary.get('overtime_rel_drop_full')} "
        f"sim_rel={summary.get('sim_rel_drop_full')} "
        f"hit20={summary.get('hit_20pct')} "
        f"dual10f={summary.get('hit_dual_10pct_full')} "
        f"dual20={summary.get('hit_dual_20pct')} "
        f"dual20f={summary.get('hit_dual_20pct_full')} "
        f"map_d10={summary.get('dual10_map_frac')} "
        f"map_d20={summary.get('dual20_map_frac')} → {outp}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
