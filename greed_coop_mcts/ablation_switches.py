"""Downgrade switches for leave-one-out ablations.

Default stack: FACN + serial + PGCP + PGFA.
StageNet neural is OFF by default (teacher staging + SLA priority_boost);
``stagenet`` token remains for explicit ablation / result_tag.

  CLI:   python -m greed_coop_mcts.solve --slot 20 --downgrade facn
  Env:   GREED_DOWNGRADE=facn,serial
  Legacy env (still honored): GREED_NO_FACN=1, GREED_NO_SERIAL=1, …

Known tokens: facn | serial | stagenet | pgcp | pgfa
"""
from __future__ import annotations

import os
from typing import Iterable

KNOWN = ("facn", "serial", "stagenet", "pgcp", "pgfa")

# Map short names → solve() kwargs that must be False when downgraded.
_FLAG_KEYS = {
    "facn": "use_facn",
    "serial": "use_serial",
    "stagenet": "use_stage_net",
    "pgcp": "use_pgcp",
    "pgfa": "use_pgfa",
}

_LEGACY_ENV = {
    "facn": "GREED_NO_FACN",
    "serial": "GREED_NO_SERIAL",
    "stagenet": "GREED_NO_STAGENET",
    "pgcp": "GREED_NO_PGCP",
    "pgfa": "GREED_NO_PGFA",
}

_TRUTHY = frozenset({"1", "on", "true", "yes"})


def parse_downgrade(spec: str | Iterable[str] | None) -> set[str]:
    """Parse ``facn,serial`` / ``facn+serial`` / iterable into a set of known tokens."""
    if spec is None:
        return set()
    if isinstance(spec, str):
        raw = spec.replace("+", ",").replace(";", ",")
        parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
    else:
        parts = [str(p).strip().lower() for p in spec if str(p).strip()]
    out: set[str] = set()
    for p in parts:
        # allow aliases
        if p in ("stage", "stage_net", "stage-net"):
            p = "stagenet"
        if p in ("no_facn", "nofacn"):
            p = "facn"
        if p in ("no_serial", "noserial"):
            p = "serial"
        # corridor / priority_rl tokens retired
        if p in (
            "corridor",
            "corridor_skill",
            "corridor-skill",
            "corr",
            "priority_rl",
            "priority",
            "pri_rl",
            "prirl",
            "priority-rl",
            "priorityrl",
            "no_priority_rl",
        ):
            continue
        if p not in _FLAG_KEYS:
            raise ValueError(
                f"unknown downgrade '{p}'; known={list(KNOWN)}"
            )
        out.add(p)
    return out


def env_downgrade() -> set[str]:
    """Union of GREED_DOWNGRADE=… and legacy GREED_NO_* envs."""
    off = parse_downgrade(os.environ.get("GREED_DOWNGRADE", "") or "")
    for token, env_key in _LEGACY_ENV.items():
        if str(os.environ.get(env_key, "")).strip().lower() in _TRUTHY:
            off.add(token)
    return off


def apply_downgrade(
    *,
    use_facn: bool = True,
    use_serial: bool = True,
    use_stage_net: bool = False,
    use_pgcp: bool = True,
    use_pgfa: bool = True,
    use_corridor_skill: bool = False,
    extra: str | Iterable[str] | None = None,
) -> dict[str, bool]:
    """Return flag dict after applying env + optional extra downgrade list."""
    del use_corridor_skill  # retired
    off = env_downgrade() | parse_downgrade(extra)
    flags = {
        "use_facn": bool(use_facn) and "facn" not in off,
        "use_serial": bool(use_serial) and "serial" not in off,
        "use_stage_net": bool(use_stage_net) and "stagenet" not in off,
        "use_pgcp": bool(use_pgcp) and "pgcp" not in off,
        "use_pgfa": bool(use_pgfa) and "pgfa" not in off,
        "use_corridor_skill": False,
    }
    return flags


def downgrade_tag(off: Iterable[str]) -> str:
    """Stable result_tag / label: full | no_facn | no_facn_no_serial | …"""
    names = sorted({str(x) for x in off if x in _FLAG_KEYS})
    if not names:
        return "full"
    return "no_" + "_no_".join(names)


def variant_to_downgrade(variant: str) -> set[str]:
    """Map ablation runner variant names → downgrade token set."""
    v = str(variant).strip().lower()
    if v in ("full", "none", ""):
        return set()
    if v.startswith("no_"):
        return parse_downgrade(v[3:].replace("_no_", ","))
    return parse_downgrade(v)


def set_env_downgrade(off: Iterable[str], *, clear_legacy: bool = True) -> None:
    """Write GREED_DOWNGRADE (+ clear/set legacy) for child processes."""
    tokens = sorted({str(x) for x in off if x in _FLAG_KEYS})
    if tokens:
        os.environ["GREED_DOWNGRADE"] = ",".join(tokens)
    else:
        os.environ.pop("GREED_DOWNGRADE", None)
    if clear_legacy:
        for token, env_key in _LEGACY_ENV.items():
            if token in tokens:
                os.environ[env_key] = "1"
            else:
                os.environ.pop(env_key, None)
