"""Urgent / SLA task helpers for RRSC claim + priority.

Task CSV schema (unchanged):
  task_id,start_point,end_point,priority,remaining_time
  priority ∈ {Normal, Urgent}; remaining_time is int ticks or None/\"None\".
"""
from __future__ import annotations

import csv
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def is_urgent(task: Optional[dict]) -> bool:
    if not task:
        return False
    return str(task.get("priority") or "").strip().lower() == "urgent"


def parse_remaining_time(raw: Any) -> Optional[int]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() in ("none", "nan", ""):
        return None
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return None


def urgent_promote_enabled() -> bool:
    v = str(os.environ.get("GREED_URGENT_PROMOTE", "1")).strip().lower()
    return v not in ("0", "false", "off", "no")


def pick_claim_task(queue: Sequence[dict]) -> Optional[dict]:
    """Station FIFO head, or first Urgent in queue when promote is on."""
    if not queue:
        return None
    if urgent_promote_enabled():
        for t in queue:
            if is_urgent(t):
                return dict(t)
    return dict(queue[0])


def claim_sort_key(
    task: dict, station: str, *, now: int = 0, release_t: int = 0
) -> Tuple[int, float, str]:
    """Lower is better: Urgent first, tighter SLA slack, then station."""
    urg = 0 if is_urgent(task) else 1
    rt = parse_remaining_time(task.get("remaining_time"))
    if rt is None:
        slack_key = 1e9
    else:
        # remaining_time is absolute budget from release → deadline = release+rt.
        slack_key = float(int(release_t) + int(rt) - int(now))
    return (urg, slack_key, str(station))


def priority_boost(
    task: Optional[dict],
    *,
    now: int = 0,
    release_t: int = 0,
    eta: Optional[float] = None,
) -> float:
    """Additive meet/StageNet priority for Urgent carriers / assignees.

    Pressure grows as wall-clock approaches the SLA deadline (release_t + RT).
    Past-deadline jobs get a hard ceiling so they clear first.
    ETA-will-miss jobs escalate earlier so meeting yields don't push them late.
    """
    if not is_urgent(task):
        return 0.0
    rt = parse_remaining_time((task or {}).get("remaining_time"))
    # Stronger base so Urgent always outranks Normal carriers under Softmax/RH.
    boost = 8e5
    if rt is None:
        return float(boost)
    deadline = int(release_t) + int(rt)
    slack = float(deadline - int(now))
    rt_f = max(1.0, float(rt))
    if slack < 0:
        # Already late — max priority, scale with overtime.
        boost += 1.2e6 + 2e3 * min(500.0, -slack)
    else:
        # Tighter remaining slack → larger boost (vs original RT alone).
        pressure = max(0.0, 1.0 - slack / rt_f)
        boost += 5e5 * pressure
        # Absolute near-miss window (≤80 ticks left).
        if slack <= 80.0:
            boost += 3e5 * (1.0 - slack / 80.0)
    if eta is not None:
        # Expected travel exceeds slack → escalate further.
        # Early soft boost when within 20-tick buffer of missing (meeting yield).
        miss = float(eta) - max(0.0, slack if rt is not None else 0.0)
        if miss > 0:
            boost += 4e5 + 1e3 * min(400.0, miss)
        elif miss > -20.0:
            boost += 1.2e5 * (1.0 + miss / 20.0)
    return float(boost)


def slack_ticks(
    task: Optional[dict], *, now: int = 0, release_t: int = 0
) -> Optional[int]:
    """Positive = time left before deadline; negative = already late."""
    if not task:
        return None
    rt = parse_remaining_time(task.get("remaining_time"))
    if rt is None:
        return None
    return int(release_t) + int(rt) - int(now)


def inject_urgent_into_rows(
    rows: List[dict],
    *,
    frac: float = 0.12,
    seed: int = 0,
    map_key: str = "",
    rt_base: int = 120,
    rt_span: int = 280,
) -> Tuple[List[dict], int]:
    """Mark ~frac of tasks Urgent with remaining_time; return (rows, n_urgent)."""
    if not rows:
        return rows, 0
    rng = random.Random((int(seed) * 1000003 + hash(map_key) % 1000003) & 0xFFFFFFFF)
    n = len(rows)
    k = max(1, int(round(float(frac) * n))) if frac > 0 else 0
    k = min(k, n)
    idxs = list(range(n))
    rng.shuffle(idxs)
    chosen = set(idxs[:k])
    out: List[dict] = []
    n_u = 0
    for i, row in enumerate(rows):
        r = dict(row)
        if i in chosen:
            r["priority"] = "Urgent"
            # Stagger deadlines so not all SLA fire at once.
            r["remaining_time"] = int(rt_base + rng.randint(0, max(0, rt_span)))
            n_u += 1
        else:
            # Keep Normal; normalize remaining_time
            if str(r.get("priority") or "").strip().lower() != "urgent":
                r["priority"] = "Normal"
                r["remaining_time"] = "None"
        out.append(r)
    return out, n_u


def inject_urgent_csv(
    path: Path,
    *,
    frac: float = 0.12,
    seed: int = 0,
    inplace: bool = True,
) -> dict:
    """Rewrite a task CSV with Urgent mix. Idempotent if already mixed (re-roll)."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = [dict(r) for r in reader]
    for col in ("task_id", "start_point", "end_point", "priority", "remaining_time"):
        if col not in fieldnames:
            fieldnames.append(col)
    new_rows, n_u = inject_urgent_into_rows(
        rows, frac=frac, seed=seed, map_key=path.stem
    )
    out_path = path if inplace else path.with_name(path.stem + "_urgent.csv")
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in new_rows:
            w.writerow(
                {
                    "task_id": r.get("task_id"),
                    "start_point": r.get("start_point"),
                    "end_point": r.get("end_point"),
                    "priority": r.get("priority") or "Normal",
                    "remaining_time": r.get("remaining_time")
                    if r.get("remaining_time") is not None
                    else "None",
                }
            )
    return {
        "path": str(out_path),
        "n": len(new_rows),
        "n_urgent": n_u,
        "frac": (n_u / max(1, len(new_rows))),
    }


def count_urgent(tasks: Sequence[Optional[dict]]) -> int:
    return sum(1 for t in tasks if is_urgent(t))


class UrgentSLATracker:
    """Track Urgent SLA against absolute deadlines (release at t=0 → deadline=RT).

    timeout: finish_t > deadline (or unfinished past deadline at episode end).
    overtime: max(0, finish_or_end - deadline) for timed-out urgents.
    """

    def __init__(self) -> None:
        # tid -> {deadline, release_t, finish_t?, overtime?}
        self.records: Dict[str, Dict[str, Any]] = {}

    def register(self, task: dict, *, release_t: int = 0) -> None:
        if not is_urgent(task):
            return
        tid = str(task.get("task_id") or "").strip()
        if not tid or tid in self.records:
            return
        rt = parse_remaining_time(task.get("remaining_time"))
        if rt is None:
            return
        self.records[tid] = {
            "release_t": int(release_t),
            "deadline": int(release_t) + int(rt),
            "remaining_time": int(rt),
            "finish_t": None,
            "timed_out": False,
            "overtime": 0,
        }

    def on_complete(self, tid: str, *, t: int) -> None:
        tid = str(tid or "").strip()
        rec = self.records.get(tid)
        if not rec or rec.get("finish_t") is not None:
            return
        finish = int(t)
        deadline = int(rec["deadline"])
        ot = max(0, finish - deadline)
        rec["finish_t"] = finish
        rec["timed_out"] = bool(ot > 0)
        rec["overtime"] = int(ot)

    def finalize(self, *, end_t: int) -> dict:
        end = int(end_t)
        n = len(self.records)
        n_to = 0
        n_done = 0
        overtimes: List[int] = []
        for rec in self.records.values():
            deadline = int(rec["deadline"])
            if rec.get("finish_t") is None:
                # Unfinished urgent always counts as timeout.
                rec["timed_out"] = True
                rec["overtime"] = int(max(0, end - deadline))
                rec["unfinished"] = True
            else:
                n_done += 1
                rec["unfinished"] = False
            if rec.get("timed_out"):
                n_to += 1
                overtimes.append(int(rec.get("overtime") or 0))
        rate = float(n_to) / float(n) if n else 0.0
        avg_ot = float(sum(overtimes) / len(overtimes)) if overtimes else 0.0
        sum_ot = int(sum(overtimes))
        return {
            "n_urgent": int(n),
            "n_urgent_done": int(n_done),
            "n_urgent_timeout": int(n_to),
            "urgent_timeout_rate": round(rate, 6),
            "urgent_avg_overtime": round(avg_ot, 3),
            "urgent_sum_overtime": sum_ot,
            "urgent_max_overtime": int(max(overtimes) if overtimes else 0),
        }
