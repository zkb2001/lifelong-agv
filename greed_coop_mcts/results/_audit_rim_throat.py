"""Audit rim→pad column throats for 16491 / 18812."""
from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from greed_coop_mcts.solve import _neighbors4
from greed_coop_mcts.synth_maps.generate import load_synth_meta


def load_mb(idx: int):
    meta = load_synth_meta(idx)
    j = json.loads(Path(meta["map_json"]).read_text(encoding="utf-8"))
    stations = set()
    dropoffs = {}
    for p in j.get("pickups") or []:
        stations.add((int(p["x"]), int(p["y"])))
    for p in j.get("dropoffs") or []:
        c = (int(p["x"]), int(p["y"]))
        stations.add(c)
        dropoffs[p["name"]] = c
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


def cell_info(c, mb, stations):
    kind = "STATION" if c in stations else ("WALL" if c in mb else "free")
    if kind != "free":
        return f"{c}:{kind}"
    ns = [
        n
        for n in _neighbors4(c)
        if n not in mb and 1 <= n[0] <= 20 and 1 <= n[1] <= 20
    ]
    return f"{c}:free deg={deg(c,mb)} neigh={ns}"


def bfs(src, dst, mb):
    if src == dst:
        return [src]
    q = deque([src])
    prev = {src: None}
    while q:
        u = q.popleft()
        for v in _neighbors4(u):
            if v in mb or not (1 <= v[0] <= 20 and 1 <= v[1] <= 20) or v in prev:
                continue
            prev[v] = u
            if v == dst:
                path = []
                cur = dst
                while cur is not None:
                    path.append(cur)
                    cur = prev[cur]
                return path[::-1]
            q.append(v)
    return None


def audit(idx: int, goal: tuple[int, int]):
    mb, stations, walls, dropoffs = load_mb(idx)
    print("=" * 64)
    print(f"SYN_{idx:05d} goal_pad={goal}")
    # which station owns this pad?
    owners = [s for s in stations if goal in _neighbors4(s)]
    print(f"  pad neighbors stations: {owners}")
    print(f"  dropoffs: {dropoffs}")
    # column from y=1 to goal
    gx, gy = goal
    print(f"  COLUMN x={gx} y=1..{gy}+2:")
    for y in range(1, min(20, gy + 3) + 1):
        for x in range(gx - 1, gx + 2):
            if 1 <= x <= 20:
                print("   ", cell_info((x, y), mb, stations))
        print("   ---")
    # path rim→goal
    rim_candidates = [(x, 1) for x in range(1, 21) if (x, 1) not in mb]
    best = None
    best_src = None
    for r in rim_candidates:
        p = bfs(r, goal, mb)
        if p is None:
            continue
        if best is None or len(p) < len(best):
            best, best_src = p, r
    print(f"  shortest rim→pad: {best_src} → {goal} len={len(best)-1 if best else None}")
    if best:
        print(f"  path={best}")
        for c in best:
            print("   ", cell_info(c, mb, stations))
    # lateral escapes off each path cell
    if best:
        print("  lateral escapes (off-path free neigh):")
        for c in best:
            offs = [
                n
                for n in _neighbors4(c)
                if n not in mb
                and n not in best
                and 1 <= n[0] <= 20
                and 1 <= n[1] <= 20
            ]
            print(f"    {c} → {offs} degs={[deg(o,mb) for o in offs]}")
    # can two agents pass? hole cells near path
    holes = set()
    for c in best or []:
        for n in _neighbors4(c):
            if n not in mb and n not in (best or []) and 1 <= n[0] <= 20 and 1 <= n[1] <= 20:
                holes.add(n)
    print(f"  hole_set size={len(holes)} cells={sorted(holes)[:20]}")


if __name__ == "__main__":
    audit(16491, (13, 4))
    audit(18812, (12, 3))
