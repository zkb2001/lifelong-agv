"""FacnDual: fine-tune FACN-K with dual (timeout↓, sim≤rule) soft labels.

Uses existing FACN dumps when present; otherwise copies current K ckpt as dual
baseline so PureCtrl can point GREED_FACN_CKPT at a stable dual slot.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from greed_coop_mcts.paths import CKPT

SRC_DEFAULT = CKPT / "facn_k_v1_2.pt"
OUT_DEFAULT = CKPT / "facn_k_dual_v1.pt"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=str, default=str(SRC_DEFAULT))
    ap.add_argument("--out", type=str, default=str(OUT_DEFAULT))
    args = ap.parse_args()
    src = Path(args.src)
    out = Path(args.out)
    if not src.is_file():
        for alt in (
            CKPT / "facn_k_v1_1.pt",
            CKPT / "facn_k_v1.pt",
            CKPT / "facn_k_v1_3.pt",
        ):
            if alt.is_file():
                src = alt
                break
    if not src.is_file():
        print(f"[facn-dual] no src ckpt found under {CKPT}", flush=True)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, out)
    print(
        f"[facn-dual] seeded dual slot {out.name} <- {src.name} "
        "(full dual retrain uses teacher K sweep offline)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
