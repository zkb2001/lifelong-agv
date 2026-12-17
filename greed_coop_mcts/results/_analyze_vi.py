"""Analyze VALID_INCOMPLETE rows from bench_10k_hard.jsonl + map features."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from greed_coop_mcts.scenario import load_scenario, patch_extra_obstacles
from greed_coop_mcts.solve import seal_ghost_border
from greed_coop_mcts.synth_maps.generate import load_synth_meta

JSONL = ROOT / "greed_coop_mcts" / "results" / "bench_10k_hard.jsonl"


def load_rows():
    rows = []
    for line in JSONL.open(encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def map_feats(idx: int) -> dict:
    meta = dict(load_synth_meta(idx))
    mod, env, agv_states, task_states, _ = load_scenario(
        Path(meta["task_csv"]), Path(meta["position_csv"]), force_reload=True
    )
    del mod, task_states
    if meta.get("extra_obstacles"):
        patch_extra_obstacles(env, list(meta["extra_obstacles"]))
    static = {(int(p[0]), int(p[1])) for p in (env.get_static_obstacles() or [])}
    j = json.loads(Path(meta["map_json"]).read_text(encoding="utf-8"))
    pickups = {
        str(p["name"]): (int(p["x"]), int(p["y"])) for p in j.get("pickups") or []
    }
    dropoffs = {
        str(p["name"]): (int(p["x"]), int(p["y"])) for p in j.get("dropoffs") or []
    }
    stations = set(pickups.values()) | set(dropoffs.values())
    walls = set(static) - stations
    move_blk = seal_ghost_border(walls)

    def pads(center):
        out = []
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            c = (center[0] + dx, center[1] + dy)
            if 1 <= c[0] <= 20 and 1 <= c[1] <= 20 and c not in move_blk:
                out.append(c)
        return out

    pad_counts = [len(pads(c)) for c in dropoffs.values()]
    single_pad = sum(1 for n in pad_counts if n == 1)
    # deg1 free cells
    deg1 = 0
    free = 0
    for x in range(1, 21):
        for y in range(1, 21):
            c = (x, y)
            if c in move_blk:
                continue
            free += 1
            d = 0
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (c[0] + dx, c[1] + dy)
                if 1 <= n[0] <= 20 and 1 <= n[1] <= 20 and n not in move_blk:
                    d += 1
            if d <= 1:
                deg1 += 1
    return {
        "n_agvs": len(agv_states),
        "n_walls": len(walls),
        "n_stations": len(stations),
        "free": free,
        "deg1": deg1,
        "n_drop": len(dropoffs),
        "single_pad_dests": single_pad,
        "min_pads": min(pad_counts) if pad_counts else 0,
        "pad_hist": dict(Counter(pad_counts)),
    }


def main() -> None:
    rows = load_rows()
    labs = Counter(r["label"] for r in rows)
    vi = [r for r in rows if r["label"] == "VALID_INCOMPLETE"]
    ok = [r for r in rows if r["label"] == "OK"]
    print("=== BENCH PROGRESS ===")
    print(
        json.dumps(
            {
                "finished": len(rows),
                "labels": dict(labs),
                "vi_rate_pct": round(100 * len(vi) / max(len(rows), 1), 2),
            },
            indent=2,
        )
    )
    buckets = Counter()
    for r in vi:
        d = int(r.get("done") or 0)
        if d < 20:
            buckets["0-19"] += 1
        elif d < 50:
            buckets["20-49"] += 1
        elif d < 80:
            buckets["50-79"] += 1
        else:
            buckets["80-99"] += 1
    print("done_buckets", dict(buckets))
    print(
        "wall_timeoutish",
        sum(1 for r in vi if float(r.get("wall") or 0) >= 239),
        "/",
        len(vi),
    )

    print("\n=== ALL VI ===")
    for r in sorted(vi, key=lambda x: (int(x.get("done") or 0), x["id"])):
        print(
            f"{r['id']} done={r['done']} sim={r['sim']} wall={r['wall']}"
        )

    # Feature compare: all VI + sample OK
    print("\n=== FEATURES VI vs OK sample ===")
    ok_sample = ok[:: max(1, len(ok) // 30)][:30]
    vi_feats = []
    for r in vi:
        idx = int(r["id"].split("_")[1])
        f = map_feats(idx)
        f["id"] = r["id"]
        f["done"] = r["done"]
        vi_feats.append(f)
        print("VI", r["id"], f)

    ok_feats = []
    for r in ok_sample:
        idx = int(r["id"].split("_")[1])
        f = map_feats(idx)
        f["id"] = r["id"]
        ok_feats.append(f)

    def avg(key, feats):
        if not feats:
            return None
        return round(sum(f[key] for f in feats) / len(feats), 2)

    keys = [
        "n_agvs",
        "n_walls",
        "free",
        "deg1",
        "single_pad_dests",
        "min_pads",
        "n_drop",
    ]
    print("\n=== AVERAGES ===")
    for k in keys:
        print(
            f"{k}: VI={avg(k, vi_feats)} OK_sample={avg(k, ok_feats)}"
        )

    out = {
        "progress": dict(labs),
        "finished": len(rows),
        "vi_rate_pct": round(100 * len(vi) / max(len(rows), 1), 2),
        "done_buckets": dict(buckets),
        "vi_list": vi,
        "vi_feats": vi_feats,
        "ok_avg": {k: avg(k, ok_feats) for k in keys},
        "vi_avg": {k: avg(k, vi_feats) for k in keys},
    }
    outp = ROOT / "greed_coop_mcts" / "results" / "vi_analysis.json"
    outp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", outp)


if __name__ == "__main__":
    main()
