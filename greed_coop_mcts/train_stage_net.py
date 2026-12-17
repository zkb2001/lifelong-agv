"""IL train StageSelectorNet v1: stage CE + priority MSE (urgent-aware teacher)."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW

from greed_coop_mcts.paths import RESULTS
from greed_coop_mcts.rule_obs import GRID
from greed_coop_mcts.scenario import load_slot_meta
from greed_coop_mcts.stage_net import (
    CAND_FEAT,
    N_CAND,
    STAGE_CKPT,
    StageSelectorNet,
    _agent_feat,
    _cand_feat,
    _manh,
    build_candidates,
    region_id,
    save_stage_net,
    teacher_kind,
    teacher_priority,
)

Cell = Tuple[int, int]
Pose = Tuple[int, int, int]
_MAP_CACHE: Dict[int, Set[Cell]] = {}


def _load_blocked(slot: int) -> Optional[Set[Cell]]:
    if slot in _MAP_CACHE:
        return set(_MAP_CACHE[slot])
    meta = load_slot_meta(slot)
    if not meta:
        return None
    blocked: Set[Cell] = set()
    jpath = Path(meta.get("map_json") or "")
    if jpath.is_file():
        data = json.loads(jpath.read_text(encoding="utf-8"))
        for p in data.get("extra_obstacles") or []:
            if isinstance(p, dict):
                blocked.add((int(p["x"]), int(p["y"])))
            else:
                blocked.add((int(p[0]), int(p[1])))
    _MAP_CACHE[slot] = set(blocked)
    return set(blocked)


def _free(rng: random.Random, blocked: Set[Cell], used: Optional[Set[Cell]] = None) -> Cell:
    used = used or set()
    for _ in range(400):
        c = (rng.randint(1, GRID - 1), rng.randint(1, GRID - 1))
        if c not in blocked and c not in used:
            return c
    return (1, 1)


def _bfs_path(src: Cell, dst: Cell, blocked: Set[Cell]) -> List[Cell]:
    if src == dst:
        return [src]
    from collections import deque

    q = deque([src])
    prev: Dict[Cell, Optional[Cell]] = {src: None}
    while q:
        cur = q.popleft()
        if cur == dst:
            break
        x, y = cur
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (x + dx, y + dy)
            if not (1 <= nxt[0] < GRID and 1 <= nxt[1] < GRID):
                continue
            if nxt in blocked or nxt in prev:
                continue
            prev[nxt] = cur
            q.append(nxt)
    if dst not in prev:
        return [src, dst]
    out = []
    cur: Optional[Cell] = dst
    while cur is not None:
        out.append(cur)
        cur = prev[cur]
    out.reverse()
    return out


def _sample(rng: random.Random, max_n: int = 16):
    slot = rng.randint(1, 40)
    blocked = _load_blocked(slot)
    if not blocked:
        blocked = {(rng.randint(2, 18), rng.randint(2, 18)) for _ in range(40)}
    n = rng.randint(3, max_n)
    stay = np.zeros((GRID, GRID), dtype=np.float32)
    heat = np.zeros((GRID, GRID), dtype=np.float32)
    for _ in range(rng.randint(0, 12)):
        c = _free(rng, blocked)
        stay[c[1], c[0]] = rng.uniform(0.2, 1.5)
        heat[c[1], c[0]] = rng.uniform(0.0, 1.0)

    names = [f"a{i}" for i in range(n)]
    poses: Dict[str, Pose] = {}
    goals: Dict[str, Cell] = {}
    paths: Dict[str, List[Cell]] = {}
    loaded: Set[str] = set()
    assigned: Set[str] = set()
    urgent: Set[str] = set()
    rt_map: Dict[str, int] = {}
    streaks: Dict[str, int] = {}
    used: Set[Cell] = set()
    p_load = rng.uniform(0.15, 0.55)
    p_asg = rng.uniform(0.10, 0.45)
    for nm in names:
        cur = _free(rng, blocked, used)
        used.add(cur)
        final = _free(rng, blocked)
        poses[nm] = (cur[0], cur[1], rng.choice([0, 90, 180, 270]))
        goals[nm] = final
        paths[nm] = _bfs_path(cur, final, blocked)
        streaks[nm] = rng.randint(0, 30)
        r = rng.random()
        if r < p_load:
            loaded.add(nm)
        elif r < p_load + p_asg:
            assigned.add(nm)
        if nm in loaded or nm in assigned:
            if rng.random() < 0.22:
                urgent.add(nm)
                # Absolute deadline budget (release_t=0); sample mid-episode now.
                rt_map[nm] = int(80 + rng.randint(0, 320))

    # Shared episode clock so teacher sees shrinking SLA slack.
    now_t = int(rng.randint(0, 200))

    occupied = {poses[nm][:2] for nm in names}
    region_occ_map: Dict[Tuple[int, int], int] = {}
    for nm in names:
        rid = region_id(goals[nm])
        region_occ_map[rid] = region_occ_map.get(rid, 0) + 1

    agent_rows = []
    cand_rows = []
    masks = []
    labels = []
    pri_t = []
    for nm in names:
        cur = poses[nm][:2]
        final = goals[nm]
        cands = build_candidates(
            cur=cur,
            final=final,
            path=paths[nm],
            blocked=blocked,
            stay_penalty=stay,
            occupied=occupied - {cur},
        )
        rid = region_id(final)
        rocc = float(region_occ_map.get(rid, 0))
        heat_v = float(heat[cur[1], cur[0]])
        af = _agent_feat(
            cur=cur,
            final=final,
            loaded=nm in loaded,
            assigned=nm in assigned,
            streak=streaks[nm],
            region_occ=rocc,
            heat=heat_v,
            urgent=nm in urgent,
        )
        cfeats = []
        mask = []
        for kind, cell in cands:
            cfeats.append(
                _cand_feat(
                    cur=cur,
                    final=final,
                    kind=kind,
                    cell=cell,
                    stay_penalty=stay,
                    occupied=occupied - {cur},
                    edge_cost=rng.uniform(1.0, 2.0),
                    region_occ=rocc,
                )
            )
            mask.append(1.0)
        while len(cfeats) < N_CAND:
            cfeats.append(np.zeros(CAND_FEAT, dtype=np.float32))
            mask.append(0.0)
        kinds = [k for k, _ in cands]
        cells = [c for _, c in cands]
        lab = teacher_kind(
            cur=cur,
            final=final,
            kinds=kinds,
            cells=cells,
            region_occ=rocc,
            streak=streaks[nm],
            heat=heat_v,
            loaded=nm in loaded,
        )
        _eta = 1.35 * float(max(0, len(paths[nm]) - 1)) + 8.0
        pri = teacher_priority(
            loaded=nm in loaded,
            assigned=nm in assigned,
            streak=streaks[nm],
            dist_final=_manh(cur, final),
            heat=heat_v,
            urgent=nm in urgent,
            remaining_time=rt_map.get(nm),
            now=now_t,
            eta=_eta,
        )
        agent_rows.append(af)
        cand_rows.append(np.stack(cfeats[:N_CAND]))
        masks.append(np.asarray(mask[:N_CAND], dtype=np.float32))
        labels.append(int(lab))
        pri_t.append(float(np.log1p(pri)))

    return {
        "agent": np.stack(agent_rows),
        "cand": np.stack(cand_rows),
        "mask": np.stack(masks),
        "label": np.asarray(labels, dtype=np.int64),
        "pri": np.asarray(pri_t, dtype=np.float32),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--out", type=str, default=str(STAGE_CKPT))
    args = ap.parse_args()

    rng = random.Random(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    device = str(args.device)
    net = StageSelectorNet().to(device)
    opt = AdamW(net.parameters(), lr=float(args.lr), weight_decay=1e-4)

    best_acc = -1.0
    best_state = None
    hist = []
    run_l = run_a = 0.0
    n_log = 0
    print(f"[stage] train urgent-aware v1 → {args.out}", flush=True)

    for step in range(1, int(args.steps) + 1):
        samples = [_sample(rng) for _ in range(int(args.batch))]
        # pad agents across batch by concatenating episode agents
        agents = np.concatenate([s["agent"] for s in samples], axis=0)
        cands = np.concatenate([s["cand"] for s in samples], axis=0)
        masks = np.concatenate([s["mask"] for s in samples], axis=0)
        labels = np.concatenate([s["label"] for s in samples], axis=0)
        pris = np.concatenate([s["pri"] for s in samples], axis=0)

        t_a = torch.from_numpy(agents).to(device)
        t_c = torch.from_numpy(cands).to(device)
        t_m = torch.from_numpy(masks).to(device)
        t_y = torch.from_numpy(labels).to(device)
        t_p = torch.from_numpy(pris).to(device)

        logits, pri = net(t_a, t_c, t_m)
        loss_ce = F.cross_entropy(logits, t_y)
        loss_pri = F.mse_loss(pri, t_p)
        loss = loss_ce + 0.25 * loss_pri
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            acc = float((logits.argmax(-1) == t_y).float().mean().item())
        run_l += float(loss.item())
        run_a += acc
        n_log += 1
        if step % 200 == 0 or step == 1:
            al = run_l / max(1, n_log)
            aa = run_a / max(1, n_log)
            print(f"[stage] step={step} loss={al:.4f} acc={aa:.3f}", flush=True)
            hist.append({"step": step, "loss": al, "acc": aa})
            if aa >= best_acc:
                best_acc = aa
                best_state = {
                    k: v.detach().cpu().clone() for k, v in net.state_dict().items()
                }
                save_stage_net(
                    net,
                    Path(args.out),
                    steps=step,
                    final_acc=aa,
                    teacher="heuristic_v1_urgent",
                )
            run_l = run_a = 0.0
            n_log = 0

    if best_state is not None:
        net.load_state_dict(best_state)
    out = save_stage_net(
        net,
        Path(args.out),
        steps=int(args.steps),
        final_acc=best_acc,
        teacher="heuristic_v1_urgent",
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "train_stage_net_urgent.json").write_text(
        json.dumps(
            {"out": str(out), "best_acc": best_acc, "hist": hist},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[stage] saved {out} best_acc={best_acc:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
