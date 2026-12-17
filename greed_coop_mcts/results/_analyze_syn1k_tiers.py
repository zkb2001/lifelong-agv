"""Stratified easy/mid/hard analysis: rule baseline vs AI teacher/post-syn1k."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT_AI = Path(__file__).resolve().parents[1]
ROOT = ROOT_AI.parents[1] / "final_version"

BASE_P = ROOT / "greed_coop_mcts" / "results" / "ablation" / "syn10k_urgent.jsonl"
RAW_P = ROOT_AI / "results" / "fleet_teacher" / "teacher_raw_syn1000.jsonl"
DUMP_P = ROOT_AI / "results" / "fleet_teacher" / "teacher_dump_filtered_syn1000.json"
IDXS_P = ROOT_AI / "results" / "ablation" / "syn1000_train_idxs.json"
H30_P = ROOT_AI / "results" / "ablation" / "ai_pure_hard30.json"
H30_OLD = None  # optional prior
PPO_H = ROOT_AI / "results" / "fleet_ppo" / "ppo_hist.json"
OUT = ROOT_AI / "results" / "ablation" / "syn1k_tier_analysis.json"


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def rew(r):
    to = float(r.get("urgent_timeout_rate") or 0)
    ot = float(r.get("urgent_avg_overtime") or 0)
    sim = float(r.get("sim") or 8e4)
    full = 1.0 if r.get("full100") else -5
    valid = 1.0 if r.get("valid") else -2
    return -6 * to - 0.002 * ot - 0.0012 * sim + valid + 2 * full


def agg(rows):
    out = {}
    for reg in ["easy", "mid", "hard", "ALL"]:
        rr = [x for x in rows if reg == "ALL" or x["regime"] == reg]
        if not rr:
            out[reg] = None
            continue
        sims = [x["sim"] for x in rr if x["full"] and x["sim"] is not None]
        out[reg] = {
            "n": len(rr),
            "to": mean([x["to"] for x in rr]),
            "ot": mean([x["ot"] for x in rr]),
            "full": mean([1.0 if x["full"] else 0.0 for x in rr]),
            "sim": mean(sims),
            "n_full": len(sims),
        }
    return out


def paired_stats(pairs):
    """pairs: dicts with bt,at,bot,aot,bsim,asim,afull,bfull,kept."""
    out = {}
    for reg in ["easy", "mid", "hard", "ALL"]:
        rr = [p for p in pairs if reg == "ALL" or p["regime"] == reg]
        if not rr:
            out[reg] = None
            continue
        to_rels, ot_rels, sim_rels = [], [], []
        win_to = win_ot = win_sim = 0
        dual10 = dual20 = 0
        for p in rr:
            bt, at = p["bt"], p["at"]
            bot, aot = p["bot"], p["aot"]
            if bt > 1e-9:
                to_rels.append((bt - at) / bt)
            elif at <= 1e-9:
                to_rels.append(0.0)
            else:
                to_rels.append(-1.0)
            if bot > 1e-9:
                ot_rels.append((bot - aot) / bot)
            elif aot <= 1e-9:
                ot_rels.append(0.0)
            else:
                ot_rels.append(-1.0)
            if (
                p["asim"] is not None
                and p["bsim"]
                and p["bsim"] > 0
                and p["afull"]
                and p["bfull"]
            ):
                sim_rels.append((p["bsim"] - p["asim"]) / p["bsim"])
                if p["asim"] < p["bsim"]:
                    win_sim += 1
            if at < bt - 1e-12:
                win_to += 1
            if aot < bot - 1e-12:
                win_ot += 1
            to_rel = (bt - at) / bt if bt > 1e-9 else (0.0 if at <= 1e-9 else -1.0)
            sim_ok = True
            if p["asim"] is not None and p["bsim"] and p["afull"] and p["bfull"]:
                sim_ok = p["asim"] <= p["bsim"] * 1.02
            if to_rel >= 0.10 and sim_ok:
                dual10 += 1
            if to_rel >= 0.20 and sim_ok:
                dual20 += 1
        n = len(rr)
        out[reg] = {
            "n": n,
            "to_rel_mean": mean(to_rels),
            "ot_rel_mean": mean(ot_rels),
            "sim_rel_mean": mean(sim_rels),
            "win_to_frac": win_to / n,
            "win_ot_frac": win_ot / n,
            "win_sim_frac": win_sim / max(1, len(sim_rels)),
            "keep_frac": mean([1.0 if p["kept"] else 0.0 for p in rr]),
            "full_ai": mean([1.0 if p["afull"] else 0.0 for p in rr]),
            "dual10_frac": dual10 / n,
            "dual20_frac": dual20 / n,
            "to_ai": mean([p["at"] for p in rr]),
            "to_base": mean([p["bt"] for p in rr]),
            "ot_ai": mean([p["aot"] for p in rr]),
            "ot_base": mean([p["bot"] for p in rr]),
            "sim_ai": mean(
                [
                    p["asim"]
                    for p in rr
                    if p["asim"] is not None and p["afull"] and p["bfull"]
                ]
            ),
            "sim_base": mean(
                [
                    p["bsim"]
                    for p in rr
                    if p["asim"] is not None and p["afull"] and p["bfull"]
                ]
            ),
        }
    return out


def main():
    base = {}
    with BASE_P.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            base[int(r["idx"])] = r

    train = set(json.load(open(IDXS_P, encoding="utf-8"))["idxs"])
    dumps = json.load(open(DUMP_P, encoding="utf-8")) if DUMP_P.is_file() else []
    keep = {int(d["idx"]) for d in dumps}

    by = defaultdict(list)
    with RAW_P.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            by[int(r["idx"])].append(r)

    # baseline on train set
    b_rows = []
    for i in train:
        b = base[i]
        b_rows.append(
            {
                "regime": b.get("regime", "?"),
                "to": float(b.get("urgent_timeout_rate") or 0),
                "ot": float(b.get("urgent_avg_overtime") or 0),
                "sim": float(b.get("sim") or 0),
                "full": bool(b.get("full100")),
            }
        )

    g_rows, best_rows, pairs_g, pairs_best = [], [], [], []
    for i, trials in by.items():
        b = base.get(i)
        if not b:
            continue
        reg = b.get("regime", "?")
        bt = float(b.get("urgent_timeout_rate") or 0)
        bot = float(b.get("urgent_avg_overtime") or 0)
        bsim = float(b.get("sim") or 0)
        bfull = bool(b.get("full100"))
        t0 = next((t for t in trials if int(t.get("trial", -1)) == 0), None)
        if t0 and not t0.get("err"):
            at = float(t0["urgent_timeout_rate"])
            aot = float(t0["urgent_avg_overtime"])
            afull = bool(t0.get("full100"))
            asim = float(t0["sim"]) if t0.get("sim") is not None else None
            g_rows.append(
                {"regime": reg, "to": at, "ot": aot, "sim": asim, "full": afull}
            )
            pairs_g.append(
                {
                    "regime": reg,
                    "bt": bt,
                    "at": at,
                    "bot": bot,
                    "aot": aot,
                    "bsim": bsim,
                    "asim": asim if afull and bfull else None,
                    "afull": afull,
                    "bfull": bfull,
                    "kept": i in keep,
                }
            )
        scored = []
        for t in trials:
            if t.get("err") or not t.get("full100") or not t.get("valid"):
                continue
            scored.append((rew(t), t))
        if scored:
            scored.sort(key=lambda x: -x[0])
            t = scored[0][1]
            at = float(t["urgent_timeout_rate"])
            aot = float(t["urgent_avg_overtime"])
            asim = float(t["sim"]) if t.get("sim") is not None else None
            best_rows.append(
                {"regime": reg, "to": at, "ot": aot, "sim": asim, "full": True}
            )
            pairs_best.append(
                {
                    "regime": reg,
                    "bt": bt,
                    "at": at,
                    "bot": bot,
                    "aot": aot,
                    "bsim": bsim,
                    "asim": asim if bfull else None,
                    "afull": True,
                    "bfull": bfull,
                    "kept": i in keep,
                }
            )

    # hard30 post-syn1k
    h30 = json.load(open(H30_P, encoding="utf-8"))
    h30_pairs = []
    for r in h30.get("rows") or []:
        i = int(r["idx"])
        b = base[i]
        reg = b.get("regime", "?")
        # bench row field names
        at = float(r.get("timeout") or r.get("urgent_timeout_rate") or 0)
        aot = float(r.get("overtime") or r.get("urgent_avg_overtime") or 0)
        asim = r.get("sim")
        afull = bool(r.get("full100"))
        bt = float(b.get("urgent_timeout_rate") or 0)
        bot = float(b.get("urgent_avg_overtime") or 0)
        bsim = float(b.get("sim") or 0)
        # prefer paired old from row if present
        if r.get("timeout_old") is not None:
            bt = float(r["timeout_old"])
        if r.get("overtime_old") is not None:
            bot = float(r["overtime_old"])
        if r.get("sim_old") is not None:
            bsim = float(r["sim_old"])
        h30_pairs.append(
            {
                "regime": reg,
                "bt": bt,
                "at": at,
                "bot": bot,
                "aot": aot,
                "bsim": bsim,
                "asim": float(asim) if asim is not None and afull else None,
                "afull": afull,
                "bfull": bool(b.get("full100")),
                "kept": False,
                "idx": i,
            }
        )

    # keep composition
    keep_by = defaultdict(int)
    for i in keep:
        keep_by[base[i].get("regime", "?")] += 1
    train_by = defaultdict(int)
    for i in train:
        train_by[base[i].get("regime", "?")] += 1

    # where AI hurts most: worst sim regressions on hard
    worst_sim = []
    for p in pairs_g:
        if p["asim"] is None or not p["bsim"]:
            continue
        rel = (p["bsim"] - p["asim"]) / p["bsim"]
        if rel < -0.05:
            worst_sim.append((rel, p["regime"], p["at"] - p["bt"], p["asim"], p["bsim"]))
    worst_sim.sort()

    ppo = json.load(open(PPO_H, encoding="utf-8")) if PPO_H.is_file() else []

    report = {
        "meta": {
            "train_n": len(train),
            "raw_maps": len(by),
            "keep_n": len(keep),
            "keep_by_regime": dict(keep_by),
            "train_by_regime": dict(train_by),
            "keep_rate_by_regime": {
                r: keep_by[r] / max(1, train_by[r]) for r in ["easy", "mid", "hard"]
            },
            "note": (
                "Teacher raw = FleetAssign meet0-init on syn1000 (pre-BC/PPO). "
                "hard30 = post syn1k BC+PPO acceptance."
            ),
        },
        "baseline_syn1000": agg(b_rows),
        "ai_greedy_meet0_init": agg(g_rows),
        "ai_best_of_3": agg(best_rows),
        "paired_greedy_vs_baseline": paired_stats(pairs_g),
        "paired_best_vs_baseline": paired_stats(pairs_best),
        "hard30_post_syn1k": {
            "summary": {
                k: h30[k]
                for k in h30
                if k != "rows"
            },
            "paired_by_regime": paired_stats(h30_pairs),
            "regime_counts": {
                r: sum(1 for p in h30_pairs if p["regime"] == r)
                for r in ["easy", "mid", "hard"]
            },
        },
        "ppo_hist": ppo,
        "worst_sim_regressions_greedy_top20": [
            {
                "sim_rel": a,
                "regime": b,
                "dto": c,
                "sim_ai": d,
                "sim_base": e,
            }
            for a, b, c, d, e in worst_sim[:20]
        ],
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # pretty print
    print("=== KEEP rates ===")
    print(report["meta"]["keep_rate_by_regime"], "keep", len(keep))
    print("=== Baseline syn1000 ===")
    for r, v in report["baseline_syn1000"].items():
        print(r, v)
    print("=== AI greedy meet0 (teacher) vs baseline relative ===")
    for r, v in report["paired_greedy_vs_baseline"].items():
        print(r, v)
    print("=== AI best-of-3 vs baseline relative ===")
    for r, v in report["paired_best_vs_baseline"].items():
        print(r, v)
    print("=== hard30 post-syn1k ===")
    print(report["hard30_post_syn1k"]["summary"])
    print(report["hard30_post_syn1k"]["paired_by_regime"])
    print(report["hard30_post_syn1k"]["regime_counts"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
