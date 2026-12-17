"""greed_coop_mcts — Meeting-RH / RRSC lifelong MAPD (paper stack).

Default policy: RRSC + StageNet + FACN-K + legal serial recovery.
"""
from __future__ import annotations

__all__ = ["solve"]


def __getattr__(name: str):
    if name == "solve":
        from greed_coop_mcts.solve import solve as _fn

        return _fn
    raise AttributeError(name)
