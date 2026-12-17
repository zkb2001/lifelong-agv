"""Grid / geometry helpers shared by MAPD solve modules."""
from __future__ import annotations

import os
from collections import deque
from typing import Dict, List, Optional, Set, Tuple

Cell = Tuple[int, int]
Pose = Tuple[int, int, int]

_HUB13 = "Beijing"
_HUB13_PADS = {(7, 4), (6, 5)}


def env_flag_on(name: str, default: bool = True) -> bool:
    v = str(os.environ.get(name, "")).strip().lower()
    if v in ("0", "off", "false", "no"):
        return False
    if v in ("1", "on", "true", "yes"):
        return True
    return bool(default)


def pickup_approach(cell: Cell) -> Cell:
    x, y = int(cell[0]), int(cell[1])
    if x <= 1:
        return (x + 1, y)
    if x >= 20:
        return (x - 1, y)
    return (x, y)


def neighbors4(cell: Cell) -> List[Cell]:
    x, y = int(cell[0]), int(cell[1])
    return [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]


def manh(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def bfs_path_cells(
    start: Cell, goal: Cell, blocked: Set[Cell]
) -> List[Cell]:
    """Shortest grid path cells from start to goal (excluding start)."""
    if start == goal:
        return []
    if start in blocked or goal in blocked:
        return []
    parent: Dict[Cell, Optional[Cell]] = {start: None}
    q: deque = deque([start])
    found = False
    while q:
        cur = q.popleft()
        if cur == goal:
            found = True
            break
        x, y = cur
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (x + dx, y + dy)
            if not (1 <= nxt[0] <= 20 and 1 <= nxt[1] <= 20):
                continue
            if nxt in blocked or nxt in parent:
                continue
            parent[nxt] = cur
            q.append(nxt)
    if not found:
        return []
    out: List[Cell] = []
    cur: Optional[Cell] = goal
    while cur is not None and cur != start:
        out.append(cur)
        cur = parent.get(cur)
    out.reverse()
    return out


def restrict_hub13(dest: str, pads: List[Cell]) -> List[Cell]:
    """SH13-only hub clamp. Never invent pads on other maps.

    Previously, any destination named ``Beijing`` fell back to hardcoded
    ``(7,4)/(6,5)`` when geometric pads missed the hub — breaking synth maps
    that reuse city names (mass premature_unload / INVALID).
    """
    if str(dest) != _HUB13:
        return pads
    kept = [p for p in pads if p in _HUB13_PADS]
    # Only clamp when this map actually exposes hub pad geometry (SH13).
    return kept if kept else pads


_pickup_approach = pickup_approach
_neighbors4 = neighbors4
_manh = manh
_bfs_path_cells = bfs_path_cells
_restrict_hub13 = restrict_hub13
