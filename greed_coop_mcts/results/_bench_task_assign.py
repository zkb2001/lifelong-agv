"""A/B or full-suite eval for PGTM-lite AI assign.

  # 30-map paired mid/hard (seed=0):
  python greed_coop_mcts/results/_bench_task_assign.py --suite sample --n-per 15

  # Full SYN 10k with AI assign ON (production default):
  python greed_coop_mcts/results/_bench_task_assign.py --suite syn10k --variants ai_assign --workers 8

  python greed_coop_mcts/results/_bench_task_assign.py --suite syn10k --summarize-only
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "greed_coop_mcts" / "results" / "ablation"
EXPORTS = ROOT / "greed_coop_mcts" / "map_exports_synth"
CKPT = ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1.pt"
BASELINE_10K = OUT / "facn_serial_ablation_syn10k.jsonl"

JSONL_SAMPLE = OUT / "task_assign_ab.jsonl"
SUMMARY_SAMPLE = OUT / "task_assign_ab_summary.json"
JSONL_10K = OUT / "task_assign_syn10k.jsonl"
SUMMARY_10K = OUT / "task_assign_syn10k_summary.json"
MD_10K = OUT / "TASK_ASSIGN_SYN10K.md"


def _syn_by_regime() -> dict[str, list[int]]:
    idx = json.loads((EXPORTS / "index.json").read_text(encoding="utf-8"))
    by: dict[str, list[int]] = {"easy": [], "mid": [], "hard": []}
    for e in idx:
        r = str(e.get("regime") or "").lower()
        if r == "medium":
            r = "mid"
        if r in by:
            by[r].append(int(e["idx"]))
    return {r: sorted(set(ids)) for r, ids in by.items()}


def _jobs_sample(
    n_per: int, seed: int, regimes: tuple[str, ...], variants: list[str]
) -> list[dict]:
    by = _syn_by_regime()
    rng = random.Random(int(seed))
    jobs: list[dict] = []
    for regime in regimes:
        ids = list(by.get(regime) or [])
        rng.shuffle(ids)
        pick = sorted(ids[: min(int(n_per), len(ids))])
        for v in variants:
            for i in pick:
                jobs.append(
                    {
                        "suite": "sample",
                        "variant": v,
                        "idx": int(i),
                        "regime": regime,
                        "id": f"SYN_{int(i)}",
                    }
                )
    return jobs


def _jobs_syn10k(variants: list[str]) -> list[dict]:
    by = _syn_by_regime()
    jobs: list[dict] = []
    # hard first so tough maps surface early
    for regime in ("hard", "mid", "easy"):
        for v in variants:
            for i in by.get(regime) or []:
                jobs.append(
                    {
                        "suite": "syn10k",
                        "variant": v,
                        "idx": int(i),
                        "regime": regime,
                        "id": f"SYN_{int(i)}",
                    }
                )
    return jobs


def _done_keys(jsonl: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not jsonl.is_file():
        return done
    with jsonl.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                done.add((str(r["variant"]), str(r["id"])))
            except Exception:
                continue
    return done


def run_one(payload: dict) -> dict:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ.pop("GREED_DOWNGRADE", None)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if CKPT.is_file():
        os.environ["GREED_FACN_CKPT"] = str(CKPT)

    use_ai = payload["variant"] == "ai_assign"
    os.environ["GREED_AI_ASSIGN"] = "1" if use_ai else "0"

    from greed_coop_mcts.solve import solve
    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    wall = float(payload["wall"])
    sim_cap = int(payload["sim"])
    t0 = time.perf_counter()
    err = None
    try:
        meta = load_synth_meta(int(payload["idx"]))
        # Silence per-tick progress spam (8 workers otherwise freeze terminals).
        r = solve(
            int(payload["idx"]),
            meta=meta,
            policy="rrsc",
            device="cpu",
            wall_timeout=wall,
            max_sim_time=sim_cap,
            progress_every=0,
            result_tag=str(payload["variant"]),
            use_ai_assign=bool(use_ai),
            use_stage_net=False,
        )
    except Exception as exc:  # noqa: BLE001
        err = f"{exc.__class__.__name__}:{exc}"
        r = {}
    wall_s = round(time.perf_counter() - t0, 2)
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    sim = r.get("sim_time")
    valid = bool(r.get("validate_ok")) if r else False
    full100 = done >= total and valid and err is None
    return {
        "variant": payload["variant"],
        "suite": payload.get("suite") or "sample",
        "id": payload["id"],
        "idx": int(payload["idx"]),
        "regime": payload["regime"],
        "done": done,
        "total": total,
        "sim": sim,
        "wall": wall_s,
        "report_wall": float(r.get("wall_seconds") or wall_s) if r else wall_s,
        "valid": valid,
        "full100": full100,
        "ok": full100,
        "use_ai_assign": bool(r.get("use_ai_assign")) if r else use_ai,
        "n_ai_assign": int(r.get("n_ai_assign") or 0),
        "err": err,
    }


def _agg_rows(rs: list[dict]) -> dict:
    if not rs:
        return {"n": 0}
    n = len(rs)
    full = [r for r in rs if r.get("full100") and r.get("sim") is not None]
    sims = [float(r["sim"]) for r in full]
    walls = [float(r["wall"]) for r in full]
    return {
        "n": n,
        "full100": f"{len(full)}/{n}",
        "VALID": f"{sum(1 for r in rs if r.get('valid'))}/{n}",
        "avg_done": round(sum(float(r.get("done") or 0) for r in rs) / n, 3),
        "avg_sim_full": round(sum(sims) / len(sims), 1) if sims else None,
        "avg_wall_full": round(sum(walls) / len(walls), 2) if walls else None,
        "n_fail": n - len(full),
    }


def summarize_sample(jsonl: Path) -> dict:
    rows: list[dict] = []
    with jsonl.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    by_id: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_id.setdefault(str(r["id"]), {})[str(r["variant"])] = r

    paired = []
    for mid, m in by_id.items():
        if "base" not in m or "ai_assign" not in m:
            continue
        b, a = m["base"], m["ai_assign"]
        if not (b.get("full100") and a.get("full100")):
            continue
        paired.append(
            {
                "id": mid,
                "regime": b.get("regime"),
                "sim_base": int(b["sim"]),
                "sim_ai": int(a["sim"]),
                "dsim": int(b["sim"]) - int(a["sim"]),
                "wall_base": float(b["wall"]),
                "wall_ai": float(a["wall"]),
            }
        )

    def _agg(items: list[dict]) -> dict:
        if not items:
            return {"n": 0}
        n = len(items)
        sb = sum(x["sim_base"] for x in items) / n
        sa = sum(x["sim_ai"] for x in items) / n
        return {
            "n": n,
            "avg_sim_base": round(sb, 1),
            "avg_sim_ai": round(sa, 1),
            "avg_dsim": round(sb - sa, 1),
            "pct_dsim": round(100.0 * (sb - sa) / max(1.0, sb), 2),
            "ai_wins": sum(1 for x in items if x["dsim"] > 0),
            "base_wins": sum(1 for x in items if x["dsim"] < 0),
            "ties": sum(1 for x in items if x["dsim"] == 0),
            "avg_wall_base": round(sum(x["wall_base"] for x in items) / n, 2),
            "avg_wall_ai": round(sum(x["wall_ai"] for x in items) / n, 2),
        }

    fail_base = sum(1 for r in rows if r["variant"] == "base" and not r.get("ok"))
    fail_ai = sum(1 for r in rows if r["variant"] == "ai_assign" and not r.get("ok"))
    out = {
        "n_rows": len(rows),
        "n_paired_full100": len(paired),
        "fail_base": fail_base,
        "fail_ai": fail_ai,
        "all": _agg(paired),
        "mid": _agg([x for x in paired if x.get("regime") == "mid"]),
        "hard": _agg([x for x in paired if x.get("regime") == "hard"]),
        "keep_rule": "pct_dsim>=5 and fail_ai<=fail_base",
        "decision": None,
    }
    pct = float(out["all"].get("pct_dsim") or 0.0)
    out["decision"] = (
        "KEEP" if pct >= 5.0 and fail_ai <= fail_base else "REVERT"
    )
    return out


def _load_old_full_baseline() -> dict[str, dict]:
    """Prior syn10k 'full' rows (StageNet ON, no AI assign) for reference."""
    out: dict[str, dict] = {}
    if not BASELINE_10K.is_file():
        return out
    with BASELINE_10K.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("variant") != "full":
                continue
            out[str(r["id"])] = r
    return out


def summarize_syn10k(jsonl: Path) -> dict:
    rows: list[dict] = []
    if jsonl.is_file():
        with jsonl.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    # last-wins
    best: dict[tuple[str, str], dict] = {}
    for r in rows:
        best[(str(r["variant"]), str(r["id"]))] = r
    rows = list(best.values())

    by_var: dict[str, list[dict]] = {}
    for r in rows:
        by_var.setdefault(str(r["variant"]), []).append(r)

    table = []
    for v, rs in sorted(by_var.items()):
        table.append({"variant": v, "regime": "ALL", **_agg_rows(rs)})
        for regime in ("easy", "mid", "hard"):
            sub = [r for r in rs if r.get("regime") == regime]
            if sub:
                table.append({"variant": v, "regime": regime, **_agg_rows(sub)})

    # paired vs prior baseline when ai_assign present
    old = _load_old_full_baseline()
    paired_ref = []
    ai_rows = {r["id"]: r for r in by_var.get("ai_assign", [])}
    for mid, a in ai_rows.items():
        b = old.get(mid)
        if not b or not a.get("full100") or not b.get("full100"):
            continue
        if a.get("sim") is None or b.get("sim") is None:
            continue
        paired_ref.append(
            {
                "id": mid,
                "regime": a.get("regime") or b.get("regime"),
                "sim_old": float(b["sim"]),
                "sim_ai": float(a["sim"]),
                "dsim": float(b["sim"]) - float(a["sim"]),
            }
        )

    def _pair_agg(items: list[dict]) -> dict:
        if not items:
            return {"n": 0}
        n = len(items)
        so = sum(x["sim_old"] for x in items) / n
        sa = sum(x["sim_ai"] for x in items) / n
        return {
            "n": n,
            "avg_sim_old_full": round(so, 1),
            "avg_sim_ai": round(sa, 1),
            "avg_dsim": round(so - sa, 1),
            "pct_dsim": round(100.0 * (so - sa) / max(1.0, so), 2),
            "ai_wins": sum(1 for x in items if x["dsim"] > 0),
            "old_wins": sum(1 for x in items if x["dsim"] < 0),
            "note": "old=facn_serial full (StageNet ON); ai=production (StageNet OFF+assign)",
        }

    summary = {
        "n_rows": len(rows),
        "table": table,
        "vs_old_full": {
            "all": _pair_agg(paired_ref),
            "easy": _pair_agg([x for x in paired_ref if x.get("regime") == "easy"]),
            "mid": _pair_agg([x for x in paired_ref if x.get("regime") == "mid"]),
            "hard": _pair_agg([x for x in paired_ref if x.get("regime") == "hard"]),
        },
        "jsonl": str(jsonl),
    }

    SUMMARY_10K.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = [
        "# Task Assign SYN 10k",
        "",
        "AI assign ON, StageNet OFF (production defaults).",
        "",
        "| variant | regime | maps | full100 | VALID | avg done | avg sim (full) | avg wall (full) |",
        "|---------|--------|------|---------|-------|----------|----------------|-----------------|",
    ]
    for r in table:
        md.append(
            f"| {r['variant']} | {r['regime']} | {r['n']} | {r['full100']} | "
            f"{r['VALID']} | {r['avg_done']} | {r['avg_sim_full']} | {r['avg_wall_full']} |"
        )
    ref = summary["vs_old_full"]["all"]
    if ref.get("n"):
        md.extend(
            [
                "",
                "## vs prior syn10k full (reference; StageNet ON)",
                "",
                f"- paired full100: {ref['n']}",
                f"- avg sim old→ai: {ref['avg_sim_old_full']} → {ref['avg_sim_ai']} "
                f"({ref['pct_dsim']}%)",
                f"- ai_wins/old_wins: {ref['ai_wins']}/{ref['old_wins']}",
                f"- note: {ref['note']}",
            ]
        )
    MD_10K.write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["sample", "syn10k"], default="sample")
    ap.add_argument(
        "--variants",
        type=str,
        default="",
        help="comma list: base,ai_assign (sample default both; syn10k default ai_assign)",
    )
    ap.add_argument("--n-per", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--wall", type=float, default=0.0)
    ap.add_argument("--sim", type=int, default=0)
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--jsonl", type=str, default="", help="override output jsonl path")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    if args.suite == "syn10k":
        jsonl = JSONL_10K
        default_variants = ["ai_assign"]
        wall = float(args.wall) if args.wall > 0 else 600.0
        sim = int(args.sim) if args.sim > 0 else 80000
    else:
        jsonl = JSONL_SAMPLE
        default_variants = ["base", "ai_assign"]
        wall = float(args.wall) if args.wall > 0 else 120.0
        sim = int(args.sim) if args.sim > 0 else 20000
    if str(args.jsonl).strip():
        jsonl = Path(args.jsonl)

    variants = [
        v.strip()
        for v in str(args.variants).split(",")
        if v.strip()
    ] or default_variants
    for v in variants:
        if v not in ("base", "ai_assign"):
            raise SystemExit(f"unknown variant: {v}")

    if args.summarize_only:
        if args.suite == "syn10k":
            s = summarize_syn10k(jsonl)
            print(json.dumps(s, indent=2), flush=True)
        else:
            s = summarize_sample(jsonl)
            SUMMARY_SAMPLE.write_text(json.dumps(s, indent=2), encoding="utf-8")
            print(json.dumps(s, indent=2), flush=True)
        return 0

    if args.suite == "syn10k":
        jobs = _jobs_syn10k(variants)
    else:
        jobs = _jobs_sample(args.n_per, args.seed, ("mid", "hard"), variants)

    done = _done_keys(jsonl)
    todo = [j for j in jobs if (j["variant"], j["id"]) not in done]
    for j in todo:
        j["wall"] = wall
        j["sim"] = sim

    print(
        f"[task_assign] suite={args.suite} variants={variants} "
        f"jobs={len(jobs)} todo={len(todo)} workers={args.workers} "
        f"wall={wall} sim={sim} -> {jsonl.name}",
        flush=True,
    )
    if not todo:
        if args.suite == "syn10k":
            print(json.dumps(summarize_syn10k(jsonl), indent=2), flush=True)
        else:
            print(json.dumps(summarize_sample(jsonl), indent=2), flush=True)
        return 0

    n_done = len(jobs) - len(todo)
    with jsonl.open("a", encoding="utf-8") as out, ProcessPoolExecutor(
        max_workers=max(1, int(args.workers))
    ) as ex:
        futs = {ex.submit(run_one, j): j for j in todo}
        for fut in as_completed(futs):
            r = fut.result()
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            n_done += 1
            print(
                f"[{n_done}/{len(jobs)}] {r['variant']:9s} {r['id']} "
                f"{r['regime']} done={r['done']}/{r['total']} sim={r['sim']} "
                f"wall={r['wall']}s ok={int(r['ok'])}",
                flush=True,
            )
            if args.suite == "syn10k" and n_done % 100 == 0:
                summarize_syn10k(jsonl)

    if args.suite == "syn10k":
        s = summarize_syn10k(jsonl)
    else:
        s = summarize_sample(jsonl)
        SUMMARY_SAMPLE.write_text(json.dumps(s, indent=2), encoding="utf-8")
    print(json.dumps(s, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
