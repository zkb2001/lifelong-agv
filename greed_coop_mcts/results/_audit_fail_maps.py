"""Static geometry audit for incomplete maps SH17 / SYN_10603."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from greed_coop_mcts.scenario import load_slot_meta
from greed_coop_mcts.solve import _neighbors4
from greed_coop_mcts.synth_maps.generate import load_synth_meta


def mb_from_json(jpath: Path):
    j = json.loads(jpath.read_text(encoding="utf-8"))
    stations = set()
    dropoffs = {}
    for p in j.get("pickups") or []:
        if isinstance(p, dict):
            stations.add((int(p["x"]), int(p["y"])))
        else:
            stations.add((int(p[0]), int(p[1])))
    for p in j.get("dropoffs") or []:
        if isinstance(p, dict):
            c = (int(p["x"]), int(p["y"]))
            dropoffs[p.get("name", str(c))] = c
            stations.add(c)
        else:
            stations.add((int(p[0]), int(p[1])))
    walls = set()
    for o in j.get("extra_obstacles") or []:
        if isinstance(o, dict):
            walls.add((int(o["x"]), int(o["y"])))
        else:
            walls.add((int(o[0]), int(o[1])))
    return walls | stations, stations, walls, dropoffs


def deg(c, mb):
    return sum(
        1
        for n in _neighbors4(c)
        if n not in mb and 1 <= n[0] <= 20 and 1 <= n[1] <= 20
    )


def audit_meta(tag: str, jpath: Path, n_agv_hint: int | None = None):
    mb, st, walls, dropoffs = mb_from_json(jpath)
    free = [(x, y) for x in range(1, 21) for y in range(1, 21) if (x, y) not in mb]
    d2 = [c for c in free if deg(c, mb) <= 2]
    print("=" * 64)
    print(f"{tag} walls={len(walls)} st={len(st)} free={len(free)} deg<=2={len(d2)}")
    print(f"  dropoffs={dropoffs}")
    # pad cul-de-sacs
    for name, stc in dropoffs.items():
        pads = [
            n
            for n in _neighbors4(stc)
            if n not in mb and 1 <= n[0] <= 20 and 1 <= n[1] <= 20
        ]
        for p in pads:
            pd = deg(p, mb)
            frees = [
                n
                for n in _neighbors4(p)
                if n not in mb and 1 <= n[0] <= 20 and 1 <= n[1] <= 20
            ]
            branch = len([f for f in frees if deg(f, mb) >= 2]) >= 2
            print(
                f"  pad {name} st={stc} pad={p} deg={pd} frees={frees} "
                f"free_degs={[deg(f, mb) for f in frees]} branchish={branch}"
            )


def main():
    sh = load_slot_meta(17)
    audit_meta("SH17", Path(sh["map_json"]))
    syn = load_synth_meta(10603)
    audit_meta("SYN_10603", Path(syn["map_json"]))


if __name__ == "__main__":
    main()
