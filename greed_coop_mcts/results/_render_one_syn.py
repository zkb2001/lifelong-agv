"""Render one SYN map layout PNG."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from greed_coop_mcts.results._render_synth_hard_png import _grid, _save_png, _to_rgb

idx = int(sys.argv[1]) if len(sys.argv) > 1 else 19790
g, info = _grid(idx)
out = Path(__file__).resolve().parent / f"{info['id']}.png"
_save_png(out, _to_rgb(g, cell=24))
print(out)
print(info)
