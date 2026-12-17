"""Pure AI control stack: SerialNet (+ optional Facn / Stage force flags)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from greed_coop_mcts.serial_net import SerialController


def pure_ctrl_enabled() -> bool:
    return os.environ.get("GREED_PURE_CTRL", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def force_stage_net() -> bool:
    # Opt-in only (Phase 3). Phase 1 PureCtrl = SerialNet without forcing Stage.
    return os.environ.get("GREED_PURE_FORCE_STAGE", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def prefer_facn_dual() -> bool:
    return os.environ.get("GREED_FACN_DUAL", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ) or pure_ctrl_enabled()


@dataclass
class PureCtrlBundle:
    serial: Optional[SerialController] = None
    force_stage: bool = False

    @classmethod
    def maybe_load(cls, *, device: str = "cpu") -> Optional["PureCtrlBundle"]:
        if not pure_ctrl_enabled():
            return None
        # Prefer dual FACN slot when present (Phase 2).
        if prefer_facn_dual() and not os.environ.get("GREED_FACN_CKPT", "").strip():
            from greed_coop_mcts.paths import CKPT

            dual = CKPT / "facn_k_dual_v1.pt"
            if dual.is_file():
                os.environ["GREED_FACN_CKPT"] = str(dual)
        serial = SerialController.maybe_load(device=device, enabled=True)
        return cls(serial=serial, force_stage=force_stage_net())

    @property
    def serial_ready(self) -> bool:
        return self.serial is not None and self.serial.enabled and self.serial.net is not None
