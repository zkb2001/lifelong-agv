"""Shared fleet-control observation for SerialNet / FacnDual / PureCtrl."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

CTRL_OBS_DIM = 16


def build_ctrl_obs(
    *,
    done: int,
    total: int,
    n_urgent_pending: int,
    n_urgent_inflight: int,
    n_carry: int,
    n_approach: int,
    n_agents: int,
    stall: int,
    wall_frac_left: float,
    near_pad_deg2: int,
    dense_maze: bool,
    busy_ratio: float,
    k_cur: int,
    k_tbc: int,
    serial_on: bool,
    ticks_since_progress: int,
    claim_hunger: int = 0,
) -> np.ndarray:
    """Fixed 16-d float32 vector in [0,1]-ish ranges."""
    tot = max(1, int(total))
    nag = max(1, int(n_agents))
    x = np.zeros(CTRL_OBS_DIM, dtype=np.float32)
    x[0] = float(done) / tot
    x[1] = float(max(0, tot - done)) / tot
    x[2] = min(1.0, n_urgent_pending / 12.0)
    x[3] = min(1.0, n_urgent_inflight / 8.0)
    x[4] = min(1.0, n_carry / nag)
    x[5] = min(1.0, n_approach / nag)
    x[6] = min(1.0, stall / 900.0)
    x[7] = float(np.clip(wall_frac_left, 0.0, 1.0))
    x[8] = min(1.0, near_pad_deg2 / 120.0)
    x[9] = 1.0 if dense_maze else 0.0
    x[10] = float(np.clip(busy_ratio, 0.0, 1.0))
    x[11] = min(1.0, k_cur / 16.0)
    x[12] = min(1.0, k_tbc / 16.0)
    x[13] = 1.0 if serial_on else 0.0
    x[14] = min(1.0, ticks_since_progress / 800.0)
    x[15] = min(1.0, claim_hunger / 200.0)
    return x


def heuristic_serial_label(
    *,
    endgame: bool,
    watchdog: bool,
    stall_serial: bool,
    serial_on: bool,
) -> int:
    """1 = want serial ON, 0 = OFF/keep parallel. Matches solve heuristics."""
    if serial_on:
        return 1
    if endgame or watchdog or stall_serial:
        return 1
    return 0
