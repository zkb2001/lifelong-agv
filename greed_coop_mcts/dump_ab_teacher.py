"""Dump FleetAssign strong trajectories into AB (true-distance) BC format.

Runs FleetAssign (v3 best_dual by default) closed-loop; for each tick converts
teacher assignments into AB gate/agv/task/pair tensors + flat action labels.
Keeps maps that stay dual-competitive vs rule baseline.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from greed_coop_mcts.paths import CKPT, RESULTS

OUT = RESULTS / "ab_teacher"
HARD120 = RESULTS / "ablation" / "hard120_urgent_idxs.json"
HOLDOUT = RESULTS / "ablation" / "hard_holdout100_idxs.json"
FACN = CKPT / "facn_k_v1_2.pt"
FLEET_BEST = CKPT / "fleet_assign_v3_best_dual.pt"
BASE = (
    Path(__file__).resolve().parents[2]
    / "final_version"
    / "greed_coop_mcts"
    / "results"
    / "ablation"
    / "syn10k_urgent.jsonl"
)

Cell = Tuple[int, int]


class FleetToABRecorder:
    """Wrap FleetAssignPolicy; record AB-format steps for BC."""

    pure_ai = True
    imitate_rule = False

    def __init__(self, fleet, *, record: bool = True):
        from greed_coop_mcts.ab_ctrl_policy import ABCtrlPolicy, ABRollout

        self.fleet = fleet
        self.feat = ABCtrlPolicy(record=False, explore=False)
        self.record = bool(record)
        self.rollout = ABRollout()
        self.n_decisions = 0
        self.n_steals = 0

    def reset_rollout(self) -> None:
        from greed_coop_mcts.ab_ctrl_policy import ABRollout

        self.rollout = ABRollout()
        if hasattr(self.fleet, "reset_rollout"):
            self.fleet.reset_rollout()

    def match(self, **kw) -> List[Tuple[str, str, dict]]:
        from greed_coop_mcts.urgent_tasks import is_urgent

        out = self.fleet.match(**kw)
        self.n_decisions = int(getattr(self.fleet, "n_decisions", 0) or 0)
        self.n_steals = int(getattr(self.fleet, "n_steals", 0) or 0)
        if not self.record:
            return out

        pose = kw.get("pose") or {}
        free_agvs = [a for a in (kw.get("free_agvs") or []) if a in pose]
        free_set = set(free_agvs)
        candidates = list(kw.get("candidates") or [])
        assigned = dict(kw.get("assigned") or {})
        drops = dict(kw.get("dropoffs") or {})
        blk = set(kw.get("blocked") or ())
        occ = set(kw.get("occupied") or ())
        pads_map = kw.get("unload_pads") or {}
        load = Counter(kw.get("dest_load") or {})
        spath = kw["spath"]
        now = int(kw.get("now") or 0)
        release_t = int(kw.get("release_t") or 0)
        slots = int(kw.get("slots") or 1)
        busy_r = float(kw.get("busy_ratio") or 0.0)
        serial_mode = bool(kw.get("serial_mode") or False)
        conflict_heat = kw.get("conflict_heat")

        open_cands = list(candidates)
        urg_open = [c for c in open_cands if is_urgent(c[1])]
        normals = [c for c in open_cands if not is_urgent(c[1])]
        assigned_sts = {st for _, st, _ in out}
        assigned_normals = any(
            (not is_urgent(task)) for _, st, task in out if st in assigned_sts
        )
        # Teacher defer: had normals + capacity but assigned none of them.
        defer = bool(normals) and (not assigned_normals) and (not serial_mode)

        steal_max = int(getattr(self.fleet, "_tick_gates", {}).get("steal_max", 2) or 2)
        steal_gain = float(
            getattr(self.fleet, "_tick_gates", {}).get("steal_gain", 4.0) or 4.0
        )
        stealable = [
            n
            for n, t in assigned.items()
            if n in pose and not is_urgent(t)
        ][: max(0, steal_max)]
        agv_pool = list(free_agvs) + [a for a in stealable if a not in free_set]

        slacks, miss_probe, cong_probe = [], [], []
        force_no_defer = False
        for st, task, door, dest in urg_open:
            _tf, slack = self.feat._task_only(
                task,
                door=door,
                dest=dest,
                now=now,
                release_t=release_t,
                load=load,
                pads_map=pads_map,
                pose=pose,
                n_urg=len(urg_open),
                slots=slots,
            )
            slacks.append(slack)
            if slack <= 0.0:
                force_no_defer = True
            if free_agvs:
                best = None
                for agv in free_agvs:
                    _pf, miss, cong = self.feat._pair_feat(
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
        if force_no_defer:
            defer = False

        gate_ctx = self.feat._gate_ctx(
            n_urg=len(urg_open),
            n_free=len(free_agvs),
            n_agv=max(1, len(pose)),
            busy_ratio=busy_r,
            serial_mode=serial_mode,
            slots=slots,
            min_slack=min(slacks) if slacks else 400.0,
            mean_miss=float(np.mean(miss_probe)) if miss_probe else 0.0,
            mean_cong=float(np.mean(cong_probe)) if cong_probe else 0.0,
            frac_late=float(np.mean([1.0 if m > 1e-6 else 0.0 for m in miss_probe]))
            if miss_probe
            else 0.0,
        )

        task_list = list(urg_open)
        if not defer:
            task_list.extend(normals)
        if serial_mode:
            task_list = task_list[:1]

        used_agv: Set[str] = set()
        used_st: Set[str] = set()
        load_mut = Counter(load)

        for agv, st, task in out:
            rem_agvs = [a for a in agv_pool if a not in used_agv]
            rem_tasks = [c for c in task_list if c[0] not in used_st]
            if not rem_agvs or not rem_tasks:
                break
            # Ensure chosen task is in rem_tasks (preempt / hidden may skip)
            if st not in {c[0] for c in rem_tasks}:
                # inject chosen task meta if present in candidates
                for c in open_cands:
                    if c[0] == st:
                        rem_tasks.append(c)
                        break
            if agv not in rem_agvs:
                rem_agvs.append(agv)

            ax, tx, px, mask, task_meta = self.feat.build_matrices(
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
                load=load_mut,
                now=now,
                release_t=release_t,
                n_urg=len(urg_open),
                slots=max(1, slots - len(used_agv)),
                busy_ratio=busy_r,
                steal_gain=steal_gain,
            )
            # Force-allow teacher choice even if steal mask filtered it.
            try:
                ai = rem_agvs.index(agv)
                ti = next(i for i, c in enumerate(task_meta) if c[0] == st)
            except (ValueError, StopIteration):
                used_agv.add(agv)
                used_st.add(st)
                continue
            mask = mask.copy()
            mask[ai, ti] = True
            flat_i = int(ai * tx.shape[0] + ti)
            from greed_coop_mcts.ab_ctrl_policy import ABStep

            self.rollout.steps.append(
                ABStep(
                    gate_ctx=gate_ctx.copy(),
                    agv_x=ax.copy(),
                    task_x=tx.copy(),
                    pair_x=px.copy(),
                    mask=mask,
                    defer=1 if defer else 0,
                    pair_flat=flat_i,
                    log_prob=0.0,
                    entropy=0.0,
                )
            )
            used_agv.add(agv)
            used_st.add(st)
            dest = ""
            for c in rem_tasks:
                if c[0] == st:
                    dest = c[3]
                    break
            if dest:
                load_mut[dest] += 1
        return out


def _run_one(payload: dict) -> dict:
    os.environ["PYTHONHASHSEED"] = str(int(payload.get("seed", 0)))
    os.environ["GREED_SKIP_TRAJ"] = "1"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_URGENT_PROMOTE"] = "1"
    os.environ["GREED_DOWNGRADE"] = "stagenet"
    os.environ["GREED_ASSIGN_RANK"] = "0"
    os.environ["GREED_PACE"] = "0"
    os.environ["GREED_ASSIGN_PURE"] = "1"
    os.environ["GREED_PURE_MEET"] = "0"
    os.environ.pop("GREED_ASSIGN_AB", None)
    os.environ.pop("GREED_ASSIGN_ORACLE", None)
    os.environ.pop("GREED_ASSIGN_RL", None)
    os.environ["GREED_FACN_CKPT"] = str(payload["facn"])
    if payload.get("fleet_ckpt"):
        os.environ["GREED_ASSIGN_CKPT"] = str(payload["fleet_ckpt"])

    import sys

    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)

    from greed_coop_mcts.ab_ctrl_policy import ABStep
    from greed_coop_mcts.fleet_assign_net import FleetAssignPolicy, load_fleet_policy, make_fleet_net
    from greed_coop_mcts.solve import solve
    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    ckpt = Path(payload["fleet_ckpt"]) if payload.get("fleet_ckpt") else None
    net = load_fleet_policy(ckpt) if ckpt and ckpt.is_file() else None
    if net is None:
        net = make_fleet_net("v3")
    fleet = FleetAssignPolicy(net, device="cpu", explore=False, record=False)
    pol = FleetToABRecorder(fleet, record=True)

    idx = int(payload["idx"])
    t0 = time.perf_counter()
    err = None
    r: Dict[str, Any] = {}
    try:
        meta = load_synth_meta(idx)
        r = solve(
            idx,
            meta=meta,
            policy="rrsc",
            device="cpu",
            wall_timeout=float(payload["wall"]),
            max_sim_time=int(payload["sim"]),
            use_facn=True,
            use_serial=True,
            use_ai_assign=True,
            assign_policy=pol,
            result_tag="ab_teacher",
            downgrade="stagenet",
        )
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"

    steps = []
    for s in pol.rollout.steps:
        assert isinstance(s, ABStep) or hasattr(s, "pair_x")
        steps.append(
            {
                "gate_ctx": np.asarray(s.gate_ctx, dtype=np.float32).tolist(),
                "agv_x": np.asarray(s.agv_x, dtype=np.float32).tolist(),
                "task_x": np.asarray(s.task_x, dtype=np.float32).tolist(),
                "pair_x": np.asarray(s.pair_x, dtype=np.float32).tolist(),
                "mask": np.asarray(s.mask, dtype=bool).tolist(),
                "defer": int(s.defer),
                "pair_flat": int(s.pair_flat),
            }
        )
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    return {
        "idx": idx,
        "err": err,
        "urgent_timeout_rate": float(r.get("urgent_timeout_rate") or 0.0),
        "urgent_avg_overtime": float(r.get("urgent_avg_overtime") or 0.0),
        "sim": r.get("sim_time"),
        "valid": bool(r.get("validate_ok")),
        "full100": bool(done >= total and total > 0),
        "done": done,
        "total": total,
        "wall": round(time.perf_counter() - t0, 2),
        "steps": steps,
        "n_steps": len(steps),
    }


def _load_base(idxs: List[int]) -> Dict[int, dict]:
    want = set(int(i) for i in idxs)
    out: Dict[int, dict] = {}
    if not BASE.is_file():
        return out
    with BASE.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            i = int(rec.get("idx") or -1)
            if i in want:
                out[i] = rec
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-maps", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--wall", type=float, default=150.0)
    ap.add_argument("--sim", type=int, default=80000)
    ap.add_argument("--fleet-ckpt", type=str, default=str(FLEET_BEST))
    ap.add_argument(
        "--set",
        type=str,
        default="hard",
        choices=["hard5", "hard30", "hard120", "hard"],
    )
    ap.add_argument("--to-ratio", type=float, default=1.05, help="keep if to <= rule*ratio")
    ap.add_argument("--sim-ratio", type=float, default=1.05)
    args = ap.parse_args()

    hold = set()
    if HOLDOUT.is_file():
        hold = set(json.loads(HOLDOUT.read_text(encoding="utf-8"))["idxs"])
    if args.set == "hard5":
        idxs = [13541, 14613, 18665, 19426, 19431]
    elif HARD120.is_file():
        pool = json.loads(HARD120.read_text(encoding="utf-8"))["idxs"]
        if args.set == "hard30":
            idxs = pool[:30]
        elif args.set == "hard120":
            idxs = pool[:120]
        else:
            idxs = [i for i in pool if i not in hold]
    else:
        idxs = [13541, 14613, 18665, 19426, 19431]
    idxs = idxs[: int(args.n_maps)]
    base = _load_base(idxs)
    facn = str(FACN if FACN.is_file() else CKPT / "facn_k_v1.pt")
    fleet = str(args.fleet_ckpt)

    OUT.mkdir(parents=True, exist_ok=True)
    print(
        f"[ab-teacher] n={len(idxs)} fleet={fleet} workers={args.workers}",
        flush=True,
    )
    payloads = [
        {
            "idx": int(i),
            "facn": facn,
            "fleet_ckpt": fleet,
            "sim": int(args.sim),
            "wall": float(args.wall),
            "seed": 7000 + j,
        }
        for j, i in enumerate(idxs)
    ]
    rows: List[dict] = []
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = [ex.submit(_run_one, p) for p in payloads]
        for fut in as_completed(futs):
            rows.append(fut.result())

    kept = []
    for r in rows:
        b = base.get(int(r["idx"])) or {}
        bt = float(b.get("urgent_timeout_rate") or 0.0)
        bsim = float(b.get("sim") or 0.0)
        to = float(r.get("urgent_timeout_rate") or 0.0)
        sim = float(r["sim"]) if r.get("sim") is not None else 1e9
        to_ok = (bt <= 1e-9 and to <= 1e-9) or (
            bt > 1e-9 and to <= bt * float(args.to_ratio) + 1e-12
        )
        sim_ok = bsim <= 0 or sim <= bsim * float(args.sim_ratio) + 1e-9
        keep = (
            (not r.get("err"))
            and bool(r.get("full100"))
            and bool(r.get("valid"))
            and to_ok
            and sim_ok
            and int(r.get("n_steps") or 0) > 0
        )
        r["keep"] = keep
        r["to_rel"] = (
            0.0
            if bt <= 1e-9 and to <= 1e-9
            else ((bt - to) / bt if bt > 1e-9 else -1.0)
        )
        print(
            f"  SYN_{r['idx']}: to={to:.3f} rel={r['to_rel']:.3f} "
            f"full={int(bool(r.get('full100')))} steps={r.get('n_steps')} "
            f"keep={int(keep)} err={r.get('err')}",
            flush=True,
        )
        if keep:
            kept.append(
                {
                    "idx": int(r["idx"]),
                    "urgent_timeout_rate": to,
                    "sim": r.get("sim"),
                    "to_rel": r["to_rel"],
                    "steps": r["steps"],
                }
            )

    raw_path = OUT / f"teacher_raw_{args.set}.jsonl"
    with raw_path.open("w", encoding="utf-8") as f:
        for r in rows:
            slim = {k: v for k, v in r.items() if k != "steps"}
            slim["n_steps"] = r.get("n_steps")
            f.write(json.dumps(slim) + "\n")
    dump_path = OUT / f"teacher_dump_filtered_{args.set}.json"
    dump_path.write_text(json.dumps(kept), encoding="utf-8")
    alias = OUT / "teacher_dump_filtered.json"
    alias.write_text(json.dumps(kept), encoding="utf-8")
    print(
        f"[ab-teacher] kept={len(kept)}/{len(rows)} -> {dump_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
