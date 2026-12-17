"""ABCtrlPolicy: A defer/steal gate + B attention bipartite assign (true distances)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from greed_coop_mcts.ab_ctrl_net import AB_CKPT, ABCtrlNet, PAIR_DIM, load_ab_ctrl
from greed_coop_mcts.task_assign import path_congestion, unload_near_count
from greed_coop_mcts.urgent_tasks import is_urgent, parse_remaining_time

Cell = Tuple[int, int]
SPath = Callable[..., int]
PoseMap = Dict[str, Sequence]


def _eta(d_pick: float, d_trip: float) -> float:
    return 1.35 * (float(d_pick) + float(d_trip)) + 8.0


@dataclass
class ABStep:
    gate_ctx: np.ndarray
    agv_x: np.ndarray
    task_x: np.ndarray
    pair_x: np.ndarray
    mask: np.ndarray
    defer: int
    pair_flat: int
    log_prob: float
    entropy: float


@dataclass
class ABRollout:
    steps: List[ABStep] = field(default_factory=list)
    episode_r: float = 0.0


class ABCtrlPolicy:
    """A+B pure AI matcher (no lex / MO residual)."""

    pure_ai = True
    imitate_rule = False

    def __init__(
        self,
        net: Optional[ABCtrlNet] = None,
        *,
        device: str = "cpu",
        temperature: float = 1.0,
        explore: bool = False,
        record: bool = False,
    ):
        self.device = device
        self.net = (net or ABCtrlNet()).to(device)
        self.temperature = float(max(1e-3, temperature))
        self.explore = bool(explore)
        self.record = bool(record)
        self.rollout = ABRollout()
        self.n_decisions = 0
        self.n_steals = 0
        self.n_defer = 0
        self._steal_gain = 4.0
        self._steal_max = 2

    def reset_rollout(self) -> None:
        self.rollout = ABRollout()

    def _gate_ctx(
        self,
        *,
        n_urg: int,
        n_free: int,
        n_agv: int,
        busy_ratio: float,
        serial_mode: bool,
        slots: int,
        min_slack: float,
        mean_miss: float,
        mean_cong: float,
        frac_late: float,
    ) -> np.ndarray:
        return np.asarray(
            [
                min(1.0, n_urg / 10.0),
                min(1.0, n_free / max(1, n_agv)),
                float(busy_ratio),
                1.0 if serial_mode else 0.0,
                min(1.0, slots / 6.0),
                np.clip(min_slack / 400.0, -2.0, 2.0),
                np.clip(mean_miss / 400.0, 0.0, 2.0),
                min(1.0, mean_cong / 20.0),
                float(frac_late),
                min(1.0, n_urg / max(1.0, float(n_free + 1))),
            ],
            dtype=np.float32,
        )

    def _agv_only(self, agv: str, *, pose: PoseMap, steal: bool, busy_ratio: float) -> np.ndarray:
        a = pose[agv][:2]
        return np.asarray(
            [
                float(a[0]) / 20.0,
                float(a[1]) / 20.0,
                1.0 if steal else 0.0,
                0.0 if steal else 1.0,
                float(busy_ratio),
                1.0,
            ],
            dtype=np.float32,
        )

    def _task_only(
        self,
        task: dict,
        *,
        door: Cell,
        dest: str,
        now: int,
        release_t: int,
        load: Counter,
        pads_map,
        pose: PoseMap,
        n_urg: int,
        slots: int,
    ) -> Tuple[np.ndarray, float]:
        rt = parse_remaining_time(task.get("remaining_time"))
        rt_f = float(rt) if rt is not None else 400.0
        slack = (
            float(int(release_t) + int(rt) - int(now)) if rt is not None else 1e9
        )
        urg = 1.0 if is_urgent(task) else 0.0
        pressure = 0.0
        if rt is not None and rt_f > 0:
            pressure = max(0.0, 1.0 - max(0.0, slack) / rt_f)
        near = float(
            unload_near_count(dest, pose=pose, unload_pads=pads_map)
            if dest and pads_map
            else 0.0
        )
        feat = np.asarray(
            [
                urg,
                np.clip(slack / 400.0, -2.0, 2.0),
                pressure,
                rt_f / 400.0,
                float(load.get(dest, 0)) / 8.0,
                near / 8.0,
                float(n_urg) / 10.0,
                float(slots) / 8.0,
            ],
            dtype=np.float32,
        )
        return feat, float(slack)

    def _pair_feat(
        self,
        agv: str,
        *,
        task: dict,
        door: Cell,
        dest: str,
        pose: PoseMap,
        spath: SPath,
        drops: Dict[str, Cell],
        blk: Set[Cell],
        occ: Set[Cell],
        conflict_heat,
        slack: float,
        steal: bool,
    ) -> Tuple[np.ndarray, float, float]:
        a = pose[agv][:2]
        a_c = (int(a[0]), int(a[1]))
        door_c = (int(door[0]), int(door[1]))
        dproxy = drops[dest] if dest in drops else door
        d_pick = float(spath(a, door))
        d_trip = float(spath(door, dproxy))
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
        eta = _eta(d_pick, d_trip)
        miss = max(0.0, eta - max(0.0, slack))
        feat = np.asarray(
            [
                d_pick / 40.0,
                d_trip / 40.0,
                cong / 40.0,
                eta / 400.0,
                np.clip(miss / 400.0, 0.0, 2.0),
                1.0 if steal else 0.0,
            ],
            dtype=np.float32,
        )
        assert feat.shape == (PAIR_DIM,)
        return feat, float(miss), float(cong)

    def _decide_gate(
        self, ctx: np.ndarray, *, force_no_defer: bool
    ) -> Tuple[bool, float, int, float, float]:
        x = torch.as_tensor(ctx, dtype=torch.float32, device=self.device)
        self.net.eval()
        with torch.no_grad():
            defer_logit, steal_g, steal_m = self.net.defer_and_steal(x)
        defer_logit = defer_logit.detach()
        if self.explore:
            dist = torch.distributions.Bernoulli(logits=defer_logit)
            defer_i = int(dist.sample().item())
            log_p = float(
                dist.log_prob(torch.tensor(float(defer_i), device=self.device)).item()
            )
            ent = float(dist.entropy().item())
        else:
            defer_i = 1 if float(defer_logit.item()) > 0.0 else 0
            log_p, ent = 0.0, 0.0
        if force_no_defer:
            defer_i = 0
        steal_gain = float(2.0 + 4.0 * torch.sigmoid(steal_g.detach()).item())
        steal_max = int(1 + 3 * torch.sigmoid(steal_m.detach()).item())
        self._steal_gain = steal_gain
        self._steal_max = steal_max
        return bool(defer_i), steal_gain, steal_max, log_p, ent

    def _pick_pair(
        self,
        agv_x: np.ndarray,
        task_x: np.ndarray,
        pair_x: np.ndarray,
        mask: np.ndarray,
        agv_ids: List[str],
        task_meta: List[Tuple[str, dict, Cell, str]],
    ) -> Tuple[Optional[Tuple[str, str, dict, bool]], int, float, float]:
        if agv_x.shape[0] == 0 or task_x.shape[0] == 0 or not mask.any():
            return None, -1, 0.0, 0.0
        ax = torch.as_tensor(agv_x, dtype=torch.float32, device=self.device)
        tx = torch.as_tensor(task_x, dtype=torch.float32, device=self.device)
        px = torch.as_tensor(pair_x, dtype=torch.float32, device=self.device)
        m = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        self.net.eval()
        with torch.no_grad():
            scores = self.net.scores(ax, tx, px)
        flat = scores.reshape(-1)
        flat_mask = m.reshape(-1)
        logits = flat.masked_fill(~flat_mask, -1e9)
        if self.explore:
            probs = F.softmax(logits / self.temperature, dim=0)
            dist = torch.distributions.Categorical(probs=probs)
            idx = int(dist.sample().item())
            log_p = float(dist.log_prob(torch.tensor(idx, device=self.device)).item())
            ent = float(dist.entropy().item())
        else:
            idx = int(torch.argmax(logits).item())
            log_p, ent = 0.0, 0.0
        if not bool(flat_mask[idx].item()):
            return None, -1, 0.0, 0.0
        n_t = task_x.shape[0]
        ai = idx // n_t
        ti = idx % n_t
        st, task, _door, _dest = task_meta[ti]
        steal = agv_ids[ai] not in getattr(self, "_free_set", set())
        return (agv_ids[ai], st, dict(task), bool(steal)), idx, log_p, ent

    def build_matrices(
        self,
        *,
        rem_agvs: List[str],
        rem_tasks: List[Tuple[str, dict, Cell, str]],
        free_set: Set[str],
        pose: PoseMap,
        spath: SPath,
        drops: Dict[str, Cell],
        blk: Set[Cell],
        occ: Set[Cell],
        conflict_heat,
        pads_map,
        load: Counter,
        now: int,
        release_t: int,
        n_urg: int,
        slots: int,
        busy_ratio: float,
        steal_gain: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List]:
        """Build agv/task/pair/mask for BC teacher & matching."""
        task_meta = list(rem_tasks)
        slacks = []
        task_feats = []
        for st, task, door, dest in task_meta:
            tf, slack = self._task_only(
                task,
                door=door,
                dest=dest,
                now=int(now),
                release_t=int(release_t),
                load=load,
                pads_map=pads_map,
                pose=pose,
                n_urg=n_urg,
                slots=slots,
            )
            task_feats.append(tf)
            slacks.append(slack)
        agv_feats = [
            self._agv_only(
                agv, pose=pose, steal=(agv not in free_set), busy_ratio=busy_ratio
            )
            for agv in rem_agvs
        ]
        a_n, t_n = len(rem_agvs), len(task_meta)
        pair = np.zeros((a_n, t_n, PAIR_DIM), dtype=np.float32)
        mask = np.ones((a_n, t_n), dtype=bool)
        for ai, agv in enumerate(rem_agvs):
            steal = agv not in free_set
            for ti, (st, task, door, dest) in enumerate(task_meta):
                pf, _miss, _cong = self._pair_feat(
                    agv,
                    task=task,
                    door=door,
                    dest=dest,
                    pose=pose,
                    spath=spath,
                    drops=drops,
                    blk=blk,
                    occ=occ,
                    conflict_heat=conflict_heat,
                    slack=slacks[ti],
                    steal=steal,
                )
                pair[ai, ti] = pf
                if steal and not is_urgent(task):
                    mask[ai, ti] = False
                elif steal and is_urgent(task):
                    frees = [a for a in rem_agvs if a in free_set]
                    if frees:
                        d_steal = float(spath(pose[agv][:2], door))
                        d_free = min(float(spath(pose[a][:2], door)) for a in frees)
                        if d_free - d_steal < steal_gain:
                            mask[ai, ti] = False
        return (
            np.stack(agv_feats).astype(np.float32),
            np.stack(task_feats).astype(np.float32),
            pair,
            mask,
            task_meta,
        )

    def match(
        self,
        *,
        free_agvs: Sequence[str],
        candidates: Sequence[Tuple[str, dict, Cell, str]],
        pose: PoseMap,
        spath: SPath,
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
    ) -> List[Tuple[str, str, dict]]:
        del approach_station, n_urg_queued
        assigned = dict(assigned or {})
        drops = dict(dropoffs or {})
        pads_map = unload_pads or {}
        blk = set(blocked or ())
        occ = set(occupied or ())
        free = [a for a in free_agvs if a in pose]
        free_set = set(free)
        self._free_set = free_set
        load = Counter(dest_load)
        busy_r = float(busy_ratio)
        out: List[Tuple[str, str, dict]] = []
        used_agv: Set[str] = set()
        used_st: Set[str] = set()

        open_cands = list(candidates)
        urg_open = [c for c in open_cands if is_urgent(c[1])]
        force_no_defer = False
        slacks = []
        miss_probe = []
        cong_probe = []
        for st, task, door, dest in urg_open:
            _tf, slack = self._task_only(
                task,
                door=door,
                dest=dest,
                now=int(now),
                release_t=int(release_t),
                load=load,
                pads_map=pads_map,
                pose=pose,
                n_urg=len(urg_open),
                slots=int(slots),
            )
            slacks.append(slack)
            if slack <= 0.0:
                force_no_defer = True
            if free:
                # true miss via nearest free AGV
                best = None
                for agv in free:
                    pf, miss, cong = self._pair_feat(
                        agv,
                        task=task,
                        door=door,
                        dest=dest,
                        pose=pose,
                        spath=spath,
                        drops=drops,
                        blk=blk,
                        occ=occ,
                        conflict_heat=conflict_heat,
                        slack=slack,
                        steal=False,
                    )
                    if best is None or miss < best[0]:
                        best = (miss, cong)
                if best:
                    miss_probe.append(best[0])
                    cong_probe.append(best[1])

        gate_ctx = self._gate_ctx(
            n_urg=len(urg_open),
            n_free=len(free),
            n_agv=max(1, len(pose)),
            busy_ratio=busy_r,
            serial_mode=bool(serial_mode),
            slots=int(slots),
            min_slack=min(slacks) if slacks else 400.0,
            mean_miss=float(np.mean(miss_probe)) if miss_probe else 0.0,
            mean_cong=float(np.mean(cong_probe)) if cong_probe else 0.0,
            frac_late=float(np.mean([1.0 if m > 1e-6 else 0.0 for m in miss_probe]))
            if miss_probe
            else 0.0,
        )
        defer, steal_gain, steal_max, g_lp, g_ent = self._decide_gate(
            gate_ctx, force_no_defer=force_no_defer
        )
        if defer:
            self.n_defer += 1

        stealable = [
            n
            for n, t in assigned.items()
            if n not in used_agv and n in pose and not is_urgent(t)
        ][: max(0, steal_max)]
        agv_pool = list(free) + list(stealable)
        if not agv_pool or not open_cands:
            return out

        task_list = list(urg_open)
        if not defer:
            task_list.extend([c for c in open_cands if not is_urgent(c[1])])
        if serial_mode:
            task_list = task_list[:1]
        if not task_list:
            return out

        max_pairs = max(1, int(slots)) if not serial_mode else 1
        for _ in range(max_pairs):
            rem_agvs = [a for a in agv_pool if a not in used_agv]
            rem_tasks = [c for c in task_list if c[0] not in used_st]
            if not rem_agvs or not rem_tasks:
                break
            ax, tx, px, mask, task_meta = self.build_matrices(
                rem_agvs=rem_agvs,
                rem_tasks=rem_tasks,
                free_set=free_set,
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
                n_urg=len(urg_open),
                slots=max(1, max_pairs - len(out)),
                busy_ratio=busy_r,
                steal_gain=steal_gain,
            )
            pick, flat_i, lp, ent = self._pick_pair(
                ax, tx, px, mask, rem_agvs, task_meta
            )
            if self.record:
                self.rollout.steps.append(
                    ABStep(
                        gate_ctx=gate_ctx.copy(),
                        agv_x=ax.copy(),
                        task_x=tx.copy(),
                        pair_x=px.copy(),
                        mask=mask.copy(),
                        defer=1 if defer else 0,
                        pair_flat=int(flat_i),
                        log_prob=float(g_lp + lp),
                        entropy=float(g_ent + ent),
                    )
                )
            if pick is None:
                break
            agv, st, task, stole = pick
            n_free_out = sum(1 for a, _, _ in out if a in free_set)
            if (not stole) and n_free_out >= int(slots):
                break
            out.append((agv, st, task))
            used_agv.add(agv)
            used_st.add(st)
            self.n_decisions += 1
            if stole:
                self.n_steals += 1
            dest = ""
            for c in rem_tasks:
                if c[0] == st:
                    dest = c[3]
                    break
            if dest:
                load[dest] += 1
            if serial_mode:
                break
        return out


def make_ab_policy(
    *,
    ckpt: Optional[str] = None,
    device: str = "cpu",
    explore: bool = False,
    record: bool = False,
    temperature: float = 1.0,
) -> ABCtrlPolicy:
    path = Path(ckpt) if ckpt else (AB_CKPT if AB_CKPT.is_file() else None)
    net = load_ab_ctrl(path, device=device) if path is not None else None
    if net is None:
        net = ABCtrlNet()
    return ABCtrlPolicy(
        net,
        device=device,
        explore=explore,
        record=record,
        temperature=temperature,
    )
