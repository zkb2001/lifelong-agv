"""Same-machine leave-one-out for FACN-K and serial recovery claims.

Uses downgrade switches (`GREED_DOWNGRADE` / `ablation_switches.py`).

Variants (default):
  full | no_facn | no_serial | no_facn_no_serial
Optional: no_stagenet | no_pgcp | no_pgfa

Suites:
  --suite sh40     SH01–40
  --suite syn30    seed-0 stratified SYN n=30/tier (easy/mid/hard)
  --suite syn10k   full SYN 10k (easy/mid/hard from index.json)
  --suite both     sh40 + syn30

Resume via JSONL key (variant, suite, id). Summarize with --summarize-only.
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
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "greed_coop_mcts" / "results" / "ablation"
EXPORTS = ROOT / "greed_coop_mcts" / "map_exports_synth"
CKPT = ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1.pt"
DEFAULT_JSONL = OUT / "facn_serial_ablation.jsonl"
DEFAULT_JSONL_10K = OUT / "facn_serial_ablation_syn10k.jsonl"
DEFAULT_SUMMARY = OUT / "facn_serial_ablation_summary.json"
DEFAULT_SUMMARY_10K = OUT / "facn_serial_ablation_syn10k_summary.json"

VARIANT_FLAGS: dict[str, dict[str, bool]] = {
    "full": {
        "use_facn": True,
        "use_serial": True,
        "use_stage_net": True,
        "use_pgcp": True,
        "use_pgfa": True,
    },
    "no_facn": {
        "use_facn": False,
        "use_serial": True,
        "use_stage_net": True,
        "use_pgcp": True,
        "use_pgfa": True,
    },
    "no_serial": {
        "use_facn": True,
        "use_serial": False,
        "use_stage_net": True,
        "use_pgcp": True,
        "use_pgfa": True,
    },
    "no_facn_no_serial": {
        "use_facn": False,
        "use_serial": False,
        "use_stage_net": True,
        "use_pgcp": True,
        "use_pgfa": True,
    },
    "no_stagenet": {
        "use_facn": True,
        "use_serial": True,
        "use_stage_net": False,
        "use_pgcp": True,
        "use_pgfa": True,
    },
    "no_pgcp": {
        "use_facn": True,
        "use_serial": True,
        "use_stage_net": True,
        "use_pgcp": False,
        "use_pgfa": True,
    },
    "no_pgfa": {
        "use_facn": True,
        "use_serial": True,
        "use_stage_net": True,
        "use_pgcp": True,
        "use_pgfa": False,
    },
}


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


def _sample_syn(n_per: int, seed: int) -> dict[str, list[int]]:
    by = _syn_by_regime()
    rng = random.Random(int(seed))
    out: dict[str, list[int]] = {}
    for r, ids in by.items():
        pick = list(ids)
        rng.shuffle(pick)
        out[r] = sorted(pick[: min(int(n_per), len(pick))])
    return out


def _jobs(
    suite: str,
    variants: list[str],
    n_per: int,
    seed: int,
    regimes: set[str] | None = None,
) -> list[dict]:
    """Build jobs. ``regimes`` filters syn30/syn10k to easy|mid|hard (aliases: medium→mid)."""
    want: set[str] | None = None
    if regimes:
        want = set()
        for r in regimes:
            rr = str(r).strip().lower()
            if rr == "medium":
                rr = "mid"
            if rr in ("easy", "mid", "hard"):
                want.add(rr)
        if not want:
            want = None

    jobs: list[dict] = []
    if suite in ("sh40", "both"):
        for v in variants:
            for s in range(1, 41):
                jobs.append(
                    {
                        "suite": "sh40",
                        "variant": v,
                        "slot": s,
                        "idx": None,
                        "regime": None,
                        "id": f"SH{s:02d}",
                    }
                )
    if suite in ("syn30", "both"):
        samples = _sample_syn(n_per, seed)
        for v in variants:
            for regime, ids in samples.items():
                if want is not None and regime not in want:
                    continue
                for i in ids:
                    jobs.append(
                        {
                            "suite": "syn30",
                            "variant": v,
                            "slot": None,
                            "idx": int(i),
                            "regime": regime,
                            "id": f"SYN_{int(i)}",
                        }
                    )
    if suite == "syn10k":
        by = _syn_by_regime()
        # Prefer hard→mid→easy when unrestricted so tough maps surface first;
        # with --regimes, keep the requested subset only.
        order = ("hard", "mid", "easy")
        for v in variants:
            for regime in order:
                ids = by.get(regime) or []
                if want is not None and regime not in want:
                    continue
                for i in ids:
                    jobs.append(
                        {
                            "suite": "syn10k",
                            "variant": v,
                            "slot": None,
                            "idx": int(i),
                            "regime": regime,
                            "id": f"SYN_{int(i)}",
                        }
                    )
    return jobs


def _done_keys(jsonl: Path) -> set[tuple[str, str, str]]:
    done: set[tuple[str, str, str]] = set()
    if not jsonl.is_file():
        return done
    with jsonl.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                done.add((str(r["variant"]), str(r["suite"]), str(r["id"])))
            except Exception:
                continue
    return done


def run_one(payload: dict) -> dict:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from greed_coop_mcts.ablation_switches import (
        set_env_downgrade,
        variant_to_downgrade,
    )
    from greed_coop_mcts.solve import solve
    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    variant = str(payload["variant"])
    flags = dict(VARIANT_FLAGS[variant])
    # Downgrade switch path: set GREED_DOWNGRADE so solve() + children see it.
    off = variant_to_downgrade(variant)
    set_env_downgrade(off, clear_legacy=True)
    if CKPT.is_file():
        os.environ["GREED_FACN_CKPT"] = str(CKPT)
    wall = float(payload["wall"])
    sim_cap = int(payload["sim"])
    t0 = time.perf_counter()
    err = None
    try:
        # Prefer --downgrade-equivalent: pass downgrade= + keep flags aligned.
        dg = ",".join(sorted(off))
        if payload["suite"] == "sh40":
            r = solve(
                int(payload["slot"]),
                policy="rrsc",
                device="cpu",
                wall_timeout=wall,
                max_sim_time=sim_cap,
                result_tag=variant,
                downgrade=dg,
                **flags,
            )
        else:
            meta = load_synth_meta(int(payload["idx"]))
            r = solve(
                int(payload["idx"]),
                meta=meta,
                policy="rrsc",
                device="cpu",
                wall_timeout=wall,
                max_sim_time=sim_cap,
                result_tag=variant,
                downgrade=dg,
                **flags,
            )
    except Exception as exc:  # noqa: BLE001
        r = {}
        err = f"{type(exc).__name__}: {exc}"
    wall_s = round(time.perf_counter() - t0, 2)
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    valid = bool(r.get("validate_ok")) if r else False
    full100 = done >= total and valid and err is None
    return {
        "variant": variant,
        "suite": payload["suite"],
        "id": payload["id"],
        "slot": payload.get("slot"),
        "idx": payload.get("idx"),
        "regime": payload.get("regime"),
        "done": done,
        "total": total,
        "sim": r.get("sim_time"),
        "wall": wall_s,
        "report_wall": r.get("wall_seconds"),
        "valid": valid,
        "full100": full100,
        "ok": full100,
        "use_facn": flags["use_facn"],
        "use_serial": flags["use_serial"],
        "use_stage_net": flags["use_stage_net"],
        "use_pgcp": flags["use_pgcp"],
        "use_pgfa": flags["use_pgfa"],
        "base_fleet_busy": r.get("base_fleet_busy"),
        "err": err,
    }


def summarize(jsonl: Path, *, summary_path: Path | None = None, md_path: Path | None = None) -> dict:
    rows: list[dict] = []
    if jsonl.is_file():
        with jsonl.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    # dedupe keep last
    best: dict[tuple[str, str, str], dict] = {}
    for r in rows:
        best[(r["variant"], r["suite"], r["id"])] = r
    rows = list(best.values())

    def avg(xs: list[float]) -> float | None:
        return round(sum(xs) / len(xs), 1) if xs else None

    table: list[dict] = []
    # group by variant x suite [x regime]
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for r in rows:
        regime = str(r.get("regime") or "ALL")
        groups.setdefault((r["variant"], r["suite"], regime), []).append(r)
        # SH rows already land in ALL (regime is None); don't double-count.
        if regime != "ALL":
            groups.setdefault((r["variant"], r["suite"], "ALL"), []).append(r)

    order_v = [
        "full",
        "no_facn",
        "no_serial",
        "no_facn_no_serial",
        "no_stagenet",
        "no_pgcp",
        "no_pgfa",
    ]
    syn_suites = ("syn30", "syn10k")
    for v in order_v:
        for suite in ("sh40", "syn30", "syn10k"):
            for regime in ("easy", "mid", "hard", "ALL"):
                rs = groups.get((v, suite, regime)) or []
                if not rs:
                    continue
                # avoid double-count: for SH, only ALL
                if suite == "sh40" and regime != "ALL":
                    continue
                n = len(rs)
                # unique by id for ALL syn (each id appears once per regime already)
                if regime == "ALL" and suite in syn_suites:
                    uniq = {r["id"]: r for r in rs}
                    rs = list(uniq.values())
                    n = len(rs)
                full = sum(1 for r in rs if r.get("full100"))
                valid = sum(1 for r in rs if r.get("valid"))
                dones = [float(r.get("done") or 0) for r in rs]
                full_rows = [r for r in rs if r.get("full100") and r.get("sim") is not None]
                sims = [float(r["sim"]) for r in full_rows]
                walls = [float(r["wall"]) for r in full_rows]
                # also all-with-sim for incomplete dagger note
                sims_all = [float(r["sim"]) for r in rs if r.get("sim") is not None]
                walls_all = [float(r["wall"]) for r in rs if r.get("wall") is not None]
                table.append(
                    {
                        "variant": v,
                        "suite": suite,
                        "regime": "medium" if regime == "mid" else regime,
                        "maps": n,
                        "full100": f"{full}/{n}",
                        "VALID": f"{valid}/{n}",
                        "avg_done": avg(dones),
                        "avg_sim_full": avg(sims),
                        "avg_wall_full": avg(walls),
                        "avg_sim_all": avg(sims_all),
                        "avg_wall_all": avg(walls_all),
                        "n_full": full,
                    }
                )
    summary = {"n_rows": len(rows), "table": table, "jsonl": str(jsonl)}
    name = str(jsonl.name).lower()
    if summary_path is not None:
        out_summary = summary_path
    elif "stagenet" in name:
        out_summary = OUT / "stagenet_ablation_syn10k_summary.json"
    elif "syn10k" in name:
        out_summary = DEFAULT_SUMMARY_10K
    else:
        out_summary = DEFAULT_SUMMARY
    if md_path is not None:
        out_md = md_path
    elif "stagenet" in name:
        out_md = OUT / "STAGENET_ABLATION_SYN10K.md"
    elif "syn10k" in name:
        out_md = OUT / "FACN_SERIAL_ABLATION_SYN10K.md"
    else:
        out_md = OUT / "FACN_SERIAL_ABLATION.md"
    out_summary.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    # markdown snapshot
    title = (
        "# StageNet Downgrade Ablation (SYN 10k)"
        if "stagenet" in name
        else "# FACN-K / Serial Recovery Ablation"
    )
    md = [
        title,
        "",
        "Same-machine leave-one-out via downgrade switches "
        "(`GREED_DOWNGRADE=stagenet` / `facn` / …). "
        "`avg_sim_full` / `avg_wall_full` over full100∧VALID only.",
        "",
        "| variant | suite | regime | maps | full100 | VALID | avg done | avg sim (full) | avg wall (full) |",
        "|---------|-------|--------|------|---------|-------|----------|----------------|-----------------|",
    ]
    for r in table:
        md.append(
            f"| {r['variant']} | {r['suite']} | {r['regime']} | {r['maps']} | "
            f"{r['full100']} | {r['VALID']} | {r['avg_done']} | "
            f"{r['avg_sim_full']} | {r['avg_wall_full']} |"
        )
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--suite",
        choices=["sh40", "syn30", "syn10k", "both"],
        default="both",
    )
    ap.add_argument(
        "--variants",
        type=str,
        default="full,no_facn,no_serial,no_facn_no_serial",
    )
    ap.add_argument("--n-per-tier", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--wall", type=float, default=600.0)
    ap.add_argument("--sim", type=int, default=80000)
    ap.add_argument(
        "--jsonl",
        type=str,
        default="",
        help="default: facn_serial_ablation.jsonl; syn10k → …_syn10k.jsonl",
    )
    ap.add_argument(
        "--regimes",
        type=str,
        default="",
        help="comma filter for syn suites: easy,mid,hard (default: all; syn10k order hard→mid→easy)",
    )
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    if str(args.jsonl).strip():
        jsonl = Path(args.jsonl)
    elif args.suite == "syn10k":
        jsonl = DEFAULT_JSONL_10K
    else:
        jsonl = DEFAULT_JSONL
    variants = [v.strip() for v in str(args.variants).split(",") if v.strip()]
    for v in variants:
        if v not in VARIANT_FLAGS:
            raise SystemExit(f"unknown variant: {v}")
    regime_set = {
        x.strip().lower()
        for x in str(args.regimes).replace(";", ",").split(",")
        if x.strip()
    } or None

    if args.summarize_only:
        s = summarize(jsonl)
        print(json.dumps({k: s[k] for k in s if k != "table"}, indent=2))
        for row in s["table"]:
            print(
                f"{row['variant']:18} {row['suite']:6} {row['regime']:7} "
                f"n={row['maps']:4} full={row['full100']:10} "
                f"sim={row['avg_sim_full']} wall={row['avg_wall_full']}"
            )
        return 0

    jobs = _jobs(
        args.suite, variants, args.n_per_tier, args.seed, regimes=regime_set
    )
    done = _done_keys(jsonl)
    pending = [
        j
        for j in jobs
        if (j["variant"], j["suite"], j["id"]) not in done
    ]
    print(
        f"[ablation] variants={variants} suite={args.suite} "
        f"jobs={len(jobs)} pending={len(pending)} workers={args.workers} "
        f"wall={args.wall} -> {jsonl.name}",
        flush=True,
    )
    if not pending:
        summarize(jsonl)
        return 0

    payloads = [
        {**j, "wall": float(args.wall), "sim": int(args.sim)} for j in pending
    ]
    n_done = len(jobs) - len(pending)
    with jsonl.open("a", encoding="utf-8") as out, ProcessPoolExecutor(
        max_workers=max(1, int(args.workers))
    ) as ex:
        futs = {ex.submit(run_one, p): p for p in payloads}
        for fut in as_completed(futs):
            row = fut.result()
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            n_done += 1
            print(
                f"[{n_done}/{len(jobs)}] {row['variant']} {row['id']} "
                f"done={row['done']}/{row['total']} sim={row['sim']} "
                f"wall={row['wall']} ok={int(row['ok'])}",
                flush=True,
            )
            if n_done % 25 == 0:
                summarize(jsonl)
    summarize(jsonl)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
