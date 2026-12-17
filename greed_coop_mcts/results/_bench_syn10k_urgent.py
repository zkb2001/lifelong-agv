"""Full SYN 10k re-run with Urgent tasks + SLA timeout metrics.

Requires task CSVs already injected (``_inject_urgent_tasks``).
Default ckpt: facn_k_v1_2.pt (falls back to v1_1 / v1).

Usage:
  python -m greed_coop_mcts.results._bench_syn10k_urgent --workers 6
  python -m greed_coop_mcts.results._bench_syn10k_urgent --summarize-only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "greed_coop_mcts" / "results" / "ablation"
EXPORTS = ROOT / "greed_coop_mcts" / "map_exports_synth"
CKPT_V12 = ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1_2.pt"
CKPT_V11 = ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1_1.pt"
CKPT_V1 = ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1.pt"
DEFAULT_JSONL = OUT / "syn10k_urgent.jsonl"
DEFAULT_SUMMARY = OUT / "syn10k_urgent_summary.json"
DEFAULT_MD = OUT / "SYN10K_URGENT.md"


def _ckpt() -> Path:
    for p in (CKPT_V12, CKPT_V11, CKPT_V1):
        if p.is_file():
            return p
    return CKPT_V1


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


def run_one(payload: dict) -> dict:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_URGENT_PROMOTE"] = "1"
    os.environ["GREED_FACN_CKPT"] = str(payload["ckpt"])
    # StageNet neural not used for Urgent SLA; teacher + priority_boost only.
    os.environ["GREED_DOWNGRADE"] = "stagenet"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from greed_coop_mcts.solve import solve
    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    idx = int(payload["idx"])
    t0 = time.perf_counter()
    err = None
    r: dict[str, Any] = {}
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
            result_tag="syn10k_urgent",
        )
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    wall = round(time.perf_counter() - t0, 2)
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    valid = bool(r.get("validate_ok")) if r else False
    full100 = done >= total and valid and err is None
    return {
        "id": f"SYN_{idx}",
        "idx": idx,
        "regime": payload["regime"],
        "done": done,
        "total": total,
        "sim": r.get("sim_time"),
        "wall": wall,
        "valid": valid,
        "full100": full100,
        "ok": err is None,
        "n_urgent": int(r.get("n_urgent") or 0),
        "n_urgent_done": int(r.get("n_urgent_done") or 0),
        "n_urgent_timeout": int(r.get("n_urgent_timeout") or 0),
        "urgent_timeout_rate": float(r.get("urgent_timeout_rate") or 0.0),
        "urgent_avg_overtime": float(r.get("urgent_avg_overtime") or 0.0),
        "urgent_sum_overtime": int(r.get("urgent_sum_overtime") or 0),
        "urgent_max_overtime": int(r.get("urgent_max_overtime") or 0),
        "err": err,
        "ckpt": str(payload["ckpt"]),
    }


def summarize(jsonl: Path) -> dict:
    rows: list[dict] = []
    if jsonl.is_file():
        with jsonl.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    best: dict[int, dict] = {}
    for r in rows:
        best[int(r["idx"])] = r
    rows = list(best.values())

    def _agg(rs: list[dict]) -> dict:
        n = len(rs)
        full = [r for r in rs if r.get("full100")]
        sims = [float(r["sim"]) for r in full if r.get("sim") is not None]
        walls = [float(r["wall"]) for r in full]
        # SLA: weight by urgent count per map
        n_u = sum(int(r.get("n_urgent") or 0) for r in rs)
        n_to = sum(int(r.get("n_urgent_timeout") or 0) for r in rs)
        sum_ot = sum(int(r.get("urgent_sum_overtime") or 0) for r in rs)
        rates = [
            float(r.get("urgent_timeout_rate") or 0.0)
            for r in rs
            if int(r.get("n_urgent") or 0) > 0
        ]
        avg_ot_map = [
            float(r.get("urgent_avg_overtime") or 0.0)
            for r in rs
            if int(r.get("n_urgent_timeout") or 0) > 0
        ]
        return {
            "maps": n,
            "full100": f"{len(full)}/{n}",
            "full100_n": len(full),
            "VALID": f"{sum(1 for r in rs if r.get('valid'))}/{n}",
            "avg_sim_full": round(sum(sims) / len(sims), 1) if sims else None,
            "avg_wall_full": round(sum(walls) / len(walls), 2) if walls else None,
            "n_urgent": n_u,
            "n_urgent_timeout": n_to,
            "urgent_timeout_rate": round(n_to / n_u, 6) if n_u else 0.0,
            "urgent_timeout_rate_map_mean": round(sum(rates) / len(rates), 6)
            if rates
            else 0.0,
            "urgent_avg_overtime": round(sum_ot / n_to, 3) if n_to else 0.0,
            "urgent_sum_overtime": sum_ot,
            "urgent_avg_overtime_map_mean": round(
                sum(avg_ot_map) / len(avg_ot_map), 3
            )
            if avg_ot_map
            else 0.0,
            "err": sum(1 for r in rs if r.get("err")),
        }

    by: dict[str, list[dict]] = {"easy": [], "mid": [], "hard": [], "ALL": []}
    for r in rows:
        reg = str(r.get("regime") or "")
        if reg in by:
            by[reg].append(r)
        by["ALL"].append(r)

    table = {k: _agg(v) for k, v in by.items() if v}
    return {
        "n_rows": len(rows),
        "ckpt": str(_ckpt()),
        "jsonl": str(jsonl),
        "sla_def": "deadline=release_t(0)+remaining_time; timeout if finish>deadline or unfinished",
        "table": table,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--wall", type=float, default=180.0)
    ap.add_argument("--sim", type=int, default=80000)
    ap.add_argument("--jsonl", type=str, default=str(DEFAULT_JSONL))
    ap.add_argument("--limit", type=int, default=0, help="0=all; else first N per tier")
    ap.add_argument("--regimes", type=str, default="easy,mid,hard")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    jsonl = Path(args.jsonl)
    if jsonl.name == DEFAULT_JSONL.name:
        summary_path = DEFAULT_SUMMARY
        md_path = DEFAULT_MD
    else:
        # e.g. syn10k_urgent_v2.jsonl → syn10k_urgent_v2_summary.json / SYN10K_URGENT_V2.md
        summary_path = jsonl.with_name(jsonl.stem + "_summary.json")
        md_path = jsonl.with_name(jsonl.stem.upper() + ".md")
    if args.summarize_only:
        summary = summarize(jsonl)
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _write_md(summary, md_path)
        print(json.dumps(summary, indent=2), flush=True)
        return 0

    ckpt = _ckpt()
    if not ckpt.is_file():
        print(f"missing ckpt {ckpt}", flush=True)
        return 1

    want = {
        x.strip().lower().replace("medium", "mid")
        for x in str(args.regimes).split(",")
        if x.strip()
    }
    by = _syn_by_regime()
    jobs = []
    for regime, ids in by.items():
        if regime not in want:
            continue
        pick = ids[: int(args.limit)] if args.limit > 0 else ids
        for idx in pick:
            jobs.append(
                {
                    "idx": int(idx),
                    "regime": regime,
                    "ckpt": str(ckpt),
                    "wall": float(args.wall),
                    "sim": int(args.sim),
                }
            )

    done_keys = set()
    if jsonl.is_file():
        for ln in jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("err"):
                continue
            done_keys.add(int(r["idx"]))
    todo = [j for j in jobs if int(j["idx"]) not in done_keys]
    print(
        f"[syn10k] ckpt={ckpt.name} jobs={len(jobs)} todo={len(todo)} "
        f"workers={args.workers}",
        flush=True,
    )

    with jsonl.open("a", encoding="utf-8") as f, ProcessPoolExecutor(
        max_workers=int(args.workers)
    ) as ex:
        futs = {ex.submit(run_one, j): j for j in todo}
        n = 0
        for fut in as_completed(futs):
            r = fut.result()
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            if n % 20 == 0 or r.get("err") or not r.get("full100"):
                print(
                    f"[syn10k] {n}/{len(todo)} {r.get('regime')} {r.get('id')} "
                    f"full={r.get('full100')} sim={r.get('sim')} "
                    f"to_rate={r.get('urgent_timeout_rate')} "
                    f"avg_ot={r.get('urgent_avg_overtime')} err={r.get('err')}",
                    flush=True,
                )

    summary = summarize(jsonl)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_md(summary, md_path)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {summary_path}", flush=True)
    return 0


def _write_md(summary: dict, path: Path | None = None) -> None:
    path = path or DEFAULT_MD
    md = [
        "# SYN 10k Urgent SLA Re-run",
        "",
        f"- ckpt: `{summary.get('ckpt')}`",
        f"- SLA: {summary.get('sla_def')}",
        f"- note: StageNet neural downgraded; SLA assign + teacher priority_boost",
        "",
        "| regime | maps | full100 | VALID | avg sim | avg wall | urgent | timeout_rate | avg overtime |",
        "|--------|------|---------|-------|---------|----------|--------|--------------|--------------|",
    ]
    for reg in ("easy", "mid", "hard", "ALL"):
        r = (summary.get("table") or {}).get(reg)
        if not r:
            continue
        md.append(
            f"| {reg} | {r['maps']} | {r['full100']} | {r['VALID']} | "
            f"{r['avg_sim_full']} | {r['avg_wall_full']} | {r['n_urgent']} | "
            f"{r['urgent_timeout_rate']} | {r['urgent_avg_overtime']} |"
        )
    path.write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
