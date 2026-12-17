"""Offline SLA+sim assignment oracle (teacher labels only).

Wraps rule D-TP/DAD/steal and adds same-pad Urgent preemption so the teacher
is a superset of the rule matcher. AssignNet imitates these labels.
"""
from __future__ import annotations

import random
from collections import Counter
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from greed_coop_mcts.assign_net import AssignStep, pair_features
from greed_coop_mcts.task_assign import (
    _eta_ticks,
    _pair_cost,
    dad_should_defer_normal,
    match_claims,
    path_congestion,
    unload_near_count,
)
from greed_coop_mcts.urgent_tasks import (
    claim_sort_key,
    is_urgent,
    parse_remaining_time,
)

Cell = Tuple[int, int]


class UrgScore:
    __slots__ = (
        "agv",
        "miss",
        "eta",
        "d_pick",
        "d_trip",
        "cost",
        "cong",
        "near",
        "dest_load",
        "feat",
        "steal",
    )

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def _score_agv(
    agv: str,
    *,
    task: dict,
    door: Cell,
    dest: str,
    pose,
    spath,
    drops: Dict[str, Cell],
    blk: Set[Cell],
    occ: Set[Cell],
    conflict_heat,
    pads_map,
    load: Counter,
    now: int,
    release_t: int,
    slack: float,
    n_pool: int,
    n_urg: int,
    slots: int,
    steal: bool,
) -> UrgScore:
    a = pose[agv][:2]
    a_c = (int(a[0]), int(a[1]))
    door_c = (int(door[0]), int(door[1]))
    dproxy = drops[dest] if dest in drops else door
    d_pick = float(spath(a, door))
    d_trip = float(spath(door, dproxy))
    eta = _eta_ticks(d_pick, d_trip)
    miss = max(0.0, eta - max(0.0, slack))
    cong = (
        path_congestion(
            a_c,
            door_c,
            blocked=blk,
            occupied=occ - {a_c},
            conflict_heat=conflict_heat,
        )
        if blk
        else 0.0
    )
    near = float(
        unload_near_count(dest, pose=pose, unload_pads=pads_map)
        if dest and pads_map
        else 0.0
    )
    dl = float(load.get(dest, 0))
    cost = _pair_cost(
        task=task,
        d_pick=d_pick,
        d_trip=d_trip,
        dest_load=dl,
        now=int(now),
        release_t=int(release_t),
        path_cong_pick=cong,
        unload_near=near,
    )
    feat = pair_features(
        task=task,
        d_pick=d_pick,
        d_trip=d_trip,
        dest_load=dl,
        now=int(now),
        release_t=int(release_t),
        n_free=int(n_pool),
        n_cand=1,
        n_urg=int(n_urg),
        busy_ratio=0.0,
        slots=int(slots),
        path_cong=float(cong),
        unload_near=near,
    )
    return UrgScore(
        agv=agv,
        miss=float(miss),
        eta=float(eta),
        d_pick=float(d_pick),
        d_trip=float(d_trip),
        cost=float(cost),
        cong=float(cong),
        near=near,
        dest_load=dl,
        feat=feat,
        steal=bool(steal),
    )


def choose_dtp(rows: Sequence[UrgScore]) -> str:
    """Soonest arrival, with congestion breaking near ties so sim can fall."""
    best = min(rows, key=lambda r: (r.eta + 0.35 * r.cong, r.cost, r.agv))
    return str(best.agv)


class SLAOraclePolicy:
    """Teacher: rule match + DAD + steal, plus same-pad Urgent steal."""

    def __init__(
        self,
        *,
        w_sla: float = 1.35,
        w_sim: float = 0.0,
        dump_il: bool = False,
    ):
        self.w_sla = float(w_sla)
        self.w_sim = float(w_sim)
        self.dump_il = bool(dump_il)
        self.imitate_rule = False
        self.rollout_steps: List[AssignStep] = []
        self.n_decisions = 0
        self.n_steals = 0

    def reset_rollout(self) -> None:
        self.rollout_steps = []

    def learned_priority_boost(self, **_kw) -> float:
        return 0.0

    @property
    def rollout(self):
        from types import SimpleNamespace

        return SimpleNamespace(steps=self.rollout_steps)

    def _sim_residual(self, **kw) -> float:
        extra = 0.0
        if float(self.w_sim) > 1e-9:
            extra += float(self.w_sim) * (
                float(kw.get("d_pick") or 0.0)
                + float(kw.get("path_cong_pick") or 0.0)
                + 0.5 * float(kw.get("path_cong_trip") or 0.0)
                + 6.0 * float(kw.get("dest_load") or 0.0)
                + 4.0 * float(kw.get("unload_near") or 0.0)
            )
        task = kw.get("task") or {}
        if is_urgent(task) and float(self.w_sla) > 1.0:
            rt = parse_remaining_time(task.get("remaining_time"))
            if rt is not None:
                slack = float(
                    int(kw.get("release_t") or 0) + int(rt) - int(kw.get("now") or 0)
                )
                eta = _eta_ticks(
                    float(kw.get("d_pick") or 0.0),
                    float(kw.get("d_trip") or 0.0),
                )
                miss = max(0.0, eta - max(0.0, slack))
                extra += (float(self.w_sla) - 1.0) * 40.0 * miss
        return float(extra)

    def match(
        self,
        *,
        free_agvs: Sequence[str],
        candidates: Sequence[Tuple[str, dict, Cell, str]],
        pose: Dict[str, Sequence],
        spath,
        dest_load: Counter,
        slots: int,
        dropoffs: Optional[Dict[str, Cell]] = None,
        now: int = 0,
        release_t: int = 0,
        busy_ratio: float = 0.0,
        assigned: Optional[Dict[str, dict]] = None,
        approach_station: Optional[Dict[str, str]] = None,
        blocked: Optional[Set[Cell]] = None,
        occupied: Optional[Set[Cell]] = None,
        conflict_heat=None,
        unload_pads: Optional[Dict[str, Sequence[Cell]]] = None,
        n_urg_queued: int = 0,
        serial_mode: bool = False,
        **_kw,
    ) -> List[Tuple[str, str, dict]]:
        del n_urg_queued, busy_ratio
        if not candidates:
            return []
        assigned = dict(assigned or {})
        approach = dict(approach_station or {})
        drops = dropoffs or {}
        blk: Set[Cell] = set(blocked or ())
        occ: Set[Cell] = set(occupied or ())
        pads_map = dict(unload_pads or {})
        load = Counter(dest_load)
        free = list(free_agvs)

        hidden_urg = []
        open_cands = []
        for row in candidates:
            st, task, door, dest = row
            if is_urgent(task) and st in approach:
                hidden_urg.append(row)
            else:
                open_cands.append(row)

        out: List[Tuple[str, str, dict]] = []
        used_agv: Set[str] = set()
        used_st: Set[str] = set()

        # Same-pad preemption: Normal approacher yields to Urgent at that pad.
        for st, task, door, dest in hidden_urg:
            agv = approach.get(st)
            if not agv or agv in used_agv:
                continue
            cur = assigned.get(agv) or {}
            if is_urgent(cur):
                continue
            out.append((agv, st, dict(task)))
            used_agv.add(agv)
            used_st.add(st)
            self.n_steals += 1
            self.n_decisions += 1
            if dest:
                load[dest] += 1

        urg_open = [c for c in open_cands if is_urgent(c[1]) and c[0] not in used_st]
        urg_open.sort(
            key=lambda row: claim_sort_key(
                row[1], row[0], now=int(now), release_t=int(release_t)
            )
        )
        choose = getattr(self, "choose_feasible", None) or choose_dtp
        deferred: Set[str] = set()
        n_urg_open = len(urg_open)
        n_steal_tick = 0

        def _free_slots_left() -> int:
            n_free_out = sum(1 for a, _, _ in out if a in free)
            return max(0, int(slots) - int(n_free_out))

        for st, task, door, dest in urg_open:
            if st in used_st or (serial_mode and out):
                continue
            rt = parse_remaining_time(task.get("remaining_time"))
            slack = (
                float(int(release_t) + int(rt) - int(now))
                if rt is not None
                else 1e9
            )
            pool_free = [a for a in free if a not in used_agv]
            stealable = []
            if n_steal_tick < 2:
                stealable = [
                    n
                    for n, t in assigned.items()
                    if n not in used_agv and not is_urgent(t)
                ]
            if not pool_free and not stealable:
                continue
            rows = [
                _score_agv(
                    name,
                    task=task,
                    door=door,
                    dest=dest,
                    pose=pose,
                    spath=spath,
                    drops=drops,
                    blk=blk,
                    occ=occ,
                    conflict_heat=conflict_heat,
                    pads_map=pads_map,
                    load=load,
                    now=int(now),
                    release_t=int(release_t),
                    slack=slack,
                    n_pool=len(pool_free) + len(stealable),
                    n_urg=n_urg_open,
                    slots=max(1, _free_slots_left()),
                    steal=name in stealable,
                )
                for name in list(pool_free) + list(stealable)
            ]
            if not rows:
                continue
            # Gate on the soonest free AGV only. A far Normal must not flip
            # the tick into soonest-arrival (that stretched SYN_10013).
            free_rows = [r for r in rows if not r.steal]
            soonest = (
                min(free_rows, key=lambda r: (r.eta, r.d_pick, r.agv))
                if free_rows
                else None
            )
            late = soonest is None or soonest.miss > 1e-6
            if late:
                rows.sort(
                    key=lambda r: (
                        r.miss,
                        r.eta,
                        r.d_pick,
                        1 if r.steal else 0,
                        r.agv,
                    )
                )
            else:
                # Still on time: keep total trip as the main key so SYN_17902
                # does not fall back to nearest pickup. Congestion only
                # breaks near ties. Steals must themselves be on time and
                # within 15 ticks of the soonest free ETA.
                soon_eta = float(soonest.eta)
                rows = [
                    r
                    for r in rows
                    if r.miss <= 1e-6 and r.eta <= soon_eta + 15.0
                ] or list(free_rows)
                rows.sort(
                    key=lambda r: (
                        r.eta + 0.25 * r.cong,
                        r.d_pick,
                        1 if r.steal else 0,
                        r.agv,
                    )
                )
            feas = [r for r in rows if not r.steal] or rows
            # Feasible set: free AGVs tied with the smallest predicted miss.
            # Zero when someone is on time; otherwise the least-late group.
            best_free_miss = min(r.miss for r in feas)
            # Several AGVs that are about as on-time as the best. The net
            # ranks inside this set; anyone clearly later stays masked out.
            rank_rows = [r for r in feas if r.miss <= best_free_miss + 20.0]
            best = rows[0]
            agv = str(best.agv)
            stole = bool(best.steal)
            # The net only reorders that feasible set. Steal stays structural.
            if choose is not choose_dtp and rank_rows and not stole:
                picked = str(choose(rank_rows))
                if picked in {r.agv for r in rank_rows}:
                    agv = picked
            if self.dump_il and rank_rows and not stole:
                ordered = list(rank_rows)
                # Shuffle so the label is not always index 0 after the sort.
                random.Random(
                    f"{int(now)}|{st}|{agv}|{len(ordered)}"
                ).shuffle(ordered)
                expert = next(
                    (i for i, r in enumerate(ordered) if r.agv == agv),
                    0,
                )
                self.rollout_steps.append(
                    AssignStep(
                        feats=np.stack([r.feat for r in ordered]),
                        action=int(expert),
                        log_prob=0.0,
                        entropy=0.0,
                        dense_r=0.0,
                        expert_action=int(expert),
                        rule_costs=np.asarray(
                            [r.eta + 0.15 * r.cong for r in ordered],
                            dtype=np.float32,
                        ),
                    )
                )
            if stole:
                free_picks = [r.d_pick for r in rows if not r.steal]
                best_free_dp = min(free_picks) if free_picks else None
                gain = (
                    1e9
                    if best_free_dp is None
                    else float(best_free_dp) - float(best.d_pick)
                )
                if gain < 4.0:
                    continue
            elif _free_slots_left() <= 0:
                continue
            if agv is None:
                continue
            chosen = next((r for r in feas if r.agv == agv), None)
            if chosen is not None and chosen.steal:
                stole = True
            elif stole:
                pass
            elif _free_slots_left() <= 0:
                continue
            out.append((agv, st, dict(task)))
            used_agv.add(agv)
            used_st.add(st)
            self.n_decisions += 1
            if stole:
                n_steal_tick += 1
                self.n_steals += 1
            if dest:
                load[dest] += 1

        defer = dad_should_defer_normal(
            urgent_cands=[
                c
                for c in urg_open
                if c[0] not in used_st and c[0] not in deferred
            ],
            free_agvs=[a for a in free if a not in used_agv],
            pose=pose,
            spath=spath,
            now=int(now),
            release_t=int(release_t),
            conflict_heat=conflict_heat,
            blocked=blk,
            occupied=occ,
            serial_mode=bool(serial_mode),
        )
        free_left = [a for a in free if a not in used_agv]
        n_free_out = sum(1 for a, _, _ in out if a in free)
        claim_slots = 1 if serial_mode else max(0, int(slots) - int(n_free_out))
        residual = self._sim_residual
        if claim_slots > 0 and free_left and open_cands:
            pairs = match_claims(
                free_agvs=free_left,
                candidates=[
                    c
                    for c in open_cands
                    if c[0] not in used_st and c[0] not in deferred
                ],
                pose=pose,
                spath=spath,
                dest_load=load,
                slots=claim_slots,
                dropoffs=drops,
                now=int(now),
                release_t=int(release_t),
                blocked=blk,
                occupied=occ,
                conflict_heat=conflict_heat,
                unload_pads=pads_map,
                defer_normal=bool(defer),
                residual_fn=residual,
            )
            for agv, st, task in pairs:
                if agv in used_agv or st in used_st:
                    continue
                out.append((agv, st, dict(task)))
                used_agv.add(agv)
                used_st.add(st)
                self.n_decisions += 1
                dest = str(task.get("destination") or task.get("end_point") or "")
                if dest:
                    load[dest] += 1

        return out

    def _dump_pairs(
        self,
        pairs: Sequence[Tuple[str, str, dict]],
        *,
        free_agvs: Sequence[str],
        assigned: Dict[str, dict],
        candidates: Sequence[Tuple[str, dict, Cell, str]],
        pose,
        spath,
        dest_load: Counter,
        dropoffs: Dict[str, Cell],
        now: int,
        release_t: int,
        blocked: Set[Cell],
        occupied: Set[Cell],
        conflict_heat,
        unload_pads,
        slots: int,
    ) -> None:
        stealable = [n for n, t in assigned.items() if not is_urgent(t)]
        pool = list(free_agvs) + [n for n in stealable if n not in list(free_agvs)]
        by_st = {st: (task, door, dest) for st, task, door, dest in candidates}
        n_urg = sum(1 for c in candidates if is_urgent(c[1]))
        for agv, st, task in pairs:
            row = by_st.get(st)
            if row is None or not pool:
                continue
            _task, door, dest = row
            feats = []
            costs = []
            expert = 0
            for i, name in enumerate(pool):
                a = pose[name][:2]
                a_c = (int(a[0]), int(a[1]))
                door_c = (int(door[0]), int(door[1]))
                dproxy = dropoffs[dest] if dest in dropoffs else door
                d_pick = float(spath(a, door))
                d_trip = float(spath(door, dproxy))
                cong_p = (
                    path_congestion(
                        a_c,
                        door_c,
                        blocked=blocked,
                        occupied=occupied - {a_c},
                        conflict_heat=conflict_heat,
                    )
                    if blocked
                    else 0.0
                )
                near = float(
                    unload_near_count(dest, pose=pose, unload_pads=unload_pads)
                    if dest and unload_pads
                    else 0
                )
                dl = float(dest_load.get(dest, 0))
                cval = _pair_cost(
                    task=task,
                    d_pick=d_pick,
                    d_trip=d_trip,
                    dest_load=dl,
                    now=int(now),
                    release_t=int(release_t),
                    path_cong_pick=cong_p,
                    unload_near=near,
                ) + self._sim_residual(
                    d_pick=d_pick,
                    path_cong_pick=cong_p,
                    dest_load=dl,
                    unload_near=near,
                )
                feat = pair_features(
                    task=task,
                    d_pick=d_pick,
                    d_trip=d_trip,
                    dest_load=dl,
                    now=int(now),
                    release_t=int(release_t),
                    n_free=len(pool),
                    n_cand=len(candidates),
                    n_urg=n_urg,
                    busy_ratio=0.0,
                    slots=int(slots),
                    is_steal=1.0 if name in stealable else 0.0,
                )
                feats.append(feat)
                costs.append(cval)
                if name == agv:
                    expert = i
            if feats:
                self.rollout_steps.append(
                    AssignStep(
                        feats=np.stack(feats),
                        action=int(expert),
                        log_prob=0.0,
                        entropy=0.0,
                        dense_r=0.0,
                        expert_action=int(expert),
                        rule_costs=np.asarray(costs, dtype=np.float32),
                    )
                )
            if agv in pool:
                pool.remove(agv)
            dest = str(task.get("destination") or "")
            if dest:
                dest_load[dest] += 1
