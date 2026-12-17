"""Paths for the standalone greed–coop MCTS package (repo-root sibling)."""
from __future__ import annotations

import os
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PKG_ROOT.parent


def _shared_maps() -> Path:
    """Maps live once at MioVerse/maps; both baseline and AI trees point here."""
    env = str(os.environ.get("MIOVERSE_MAPS", "") or "").strip()
    if env:
        p = Path(env)
    else:
        p = REPO_ROOT.parent / "maps"
    p.mkdir(parents=True, exist_ok=True)
    return p


MAPS_ROOT = _shared_maps()
RESULTS = PKG_ROOT / "results"
CKPT = PKG_ROOT / "checkpoints"
TRAJ = RESULTS / "trajectories"
MAP_EXPORTS_SYNTH = MAPS_ROOT / "map_exports_synth"
MAP_EXPORTS_ASSIGN_TRAIN = MAPS_ROOT / "map_exports_assign_train"
MAP_EXPORTS = MAPS_ROOT / "map_editor_exports"

# Shared simulation assets (data only — not ECBS / Hier solvers).
ENGINE_PY = REPO_ROOT / "simulation" / "engine.py"

COSTTRACER_CKPT = CKPT / "cost_tracer_v1.pt"
TRANSFORMER_CKPT = CKPT / "mapd_transformer_v1.pt"
RULE_CKPT = CKPT / "global_rule_transformer_v1.pt"

for d in (RESULTS, CKPT, TRAJ, MAP_EXPORTS_SYNTH, MAP_EXPORTS_ASSIGN_TRAIN, MAP_EXPORTS):
    d.mkdir(parents=True, exist_ok=True)
