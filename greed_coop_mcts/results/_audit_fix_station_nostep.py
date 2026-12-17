"""Audit SYN maps under station no-step; regenerate broken ones in-place."""
from __future__ import annotations

import csv
import json
import os
import random
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from greed_coop_mcts.synth_maps.generate import (  # noqa: E402
    generate_one,
    write_map,
    _validate_layout,
)

EXPORTS = ROOT / "greed_coop_mcts" / "map_exports_synth"
OUT_JSON = ROOT / "greed_coop_mcts" / "results" / "station_nostep_audit.json"


def _check_export(idx: int) -> dict:
    sid = f"SYN_{idx:05d}"
    data = json.loads((EXPORTS / f"{sid}.json").read_text(encoding="utf-8"))
    pickups = list(data.get("pickups") or [])
    dropoffs = list(data.get("dropoffs") or [])
    blocked = {tuple(map(int, o)) for o in (data.get("extra_obstacles") or [])}
    agvs = []
    with (EXPORTS / f"{sid}_position.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("type") == "agv":
                agvs.append(
                    {
                        "name": row["name"],
                        "x": int(row["x"]),
                        "y": int(row["y"]),
                        "pitch": int(row.get("pitch") or 90),
                    }
                )
    ok = _validate_layout(pickups, dropoffs, blocked, agvs)
    return {
        "id": sid,
        "idx": idx,
        "regime": str(data.get("regime") or "hard"),
        "ok": bool(ok),
        "n_obs": len(blocked),
        "n_agvs": len(agvs),
        "n_drop": len(dropoffs),
    }


def _all_ids() -> list[int]:
    ids = []
    for p in EXPORTS.glob("SYN_*.json"):
        stem = p.stem
        if "_position" in stem or "_task" in stem:
            continue
        try:
            ids.append(int(stem.split("_")[1]))
        except Exception:
            pass
    return sorted(set(ids))


def main() -> int:
    ids = _all_ids()
    print(f"[audit] maps={len(ids)}", flush=True)
    bad: list[dict] = []
    good = 0
    for i, idx in enumerate(ids, 1):
        row = _check_export(idx)
        if row["ok"]:
            good += 1
        else:
            bad.append(row)
        if i == 1 or i % 1000 == 0 or i == len(ids):
            print(
                f"[audit] {i}/{len(ids)} ok={good} bad={len(bad)}",
                flush=True,
            )

    report = {
        "n": len(ids),
        "ok": good,
        "bad": len(bad),
        "bad_ids": [r["id"] for r in bad],
        "bad_rows": bad,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[audit] wrote {OUT_JSON} bad={len(bad)}", flush=True)

    if not bad:
        print("[fix] nothing to repair", flush=True)
        return 0

    # Preserve uniqueness against surviving good maps.
    seen_fp: set[str] = set()
    for p in EXPORTS.glob("SYN_*.json"):
        if "_position" in p.stem or "_task" in p.stem:
            continue
        try:
            fp = json.loads(p.read_text(encoding="utf-8")).get("fingerprint")
            if fp:
                seen_fp.add(str(fp))
        except Exception:
            pass

    rng = random.Random(20261117)
    fixed = 0
    failed: list[str] = []
    for j, row in enumerate(bad, 1):
        idx = int(row["idx"])
        regime = str(row.get("regime") or "hard")
        # Drop old fingerprint so a rewritten layout can reuse idx.
        old = EXPORTS / f"SYN_{idx:05d}.json"
        if old.is_file():
            try:
                old_fp = json.loads(old.read_text(encoding="utf-8")).get("fingerprint")
                if old_fp:
                    seen_fp.discard(str(old_fp))
            except Exception:
                pass
        bundle = None
        for t in range(400):
            cand = generate_one(rng, idx, regime=regime)
            if cand is None:
                continue
            fp = cand["fingerprint"]
            if fp in seen_fp:
                continue
            # Double-check road rule.
            if not _validate_layout(
                cand["pickups"],
                cand["dropoffs"],
                {tuple(o) for o in cand["json"]["extra_obstacles"]},
                cand["agvs"],
            ):
                continue
            seen_fp.add(fp)
            bundle = cand
            break
        if bundle is None:
            failed.append(row["id"])
            print(f"[fix] FAIL {row['id']} regime={regime}", flush=True)
            continue
        write_map(bundle, EXPORTS)
        fixed += 1
        if j == 1 or j % 50 == 0 or j == len(bad):
            print(
                f"[fix] {j}/{len(bad)} fixed={fixed} failed={len(failed)} "
                f"last={bundle['id']} regime={regime}",
                flush=True,
            )

    # Refresh index.json from surviving exports.
    index = []
    for idx in _all_ids():
        sid = f"SYN_{idx:05d}"
        data = json.loads((EXPORTS / f"{sid}.json").read_text(encoding="utf-8"))
        index.append(
            {
                "id": sid,
                "idx": idx,
                "n": int(data.get("n_agvs") or 0),
                "free": None,
                "n_obs": int(len(data.get("extra_obstacles") or [])),
                "near": None,
                "k_tbc": None,
                "idle_pool": None,
                "regime": str(data.get("regime") or ""),
                "fingerprint": data.get("fingerprint"),
            }
        )
    (EXPORTS / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")

    # Re-audit
    bad2 = []
    for idx in _all_ids():
        row = _check_export(idx)
        if not row["ok"]:
            bad2.append(row["id"])
    summary = {
        "repaired": fixed,
        "repair_failed": failed,
        "post_bad": bad2,
        "post_ok": len(_all_ids()) - len(bad2),
        "n": len(_all_ids()),
    }
    print("SUMMARY", json.dumps(summary), flush=True)
    (ROOT / "greed_coop_mcts" / "results" / "station_nostep_fix_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return 0 if not bad2 and not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
