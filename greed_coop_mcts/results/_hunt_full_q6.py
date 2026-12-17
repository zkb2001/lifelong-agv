"""Full catalog hunt after Q6: SH01-40 + all SYN_*.

SH: full trajectory validation (GREED_SKIP_TRAJ=0).
SYN: online validation (GREED_SKIP_TRAJ=1), same as prior 10k hunts;
     OK requires validate_ok + done==total + mot/coll/swap/hard_wall==0.

Env:
  GREED_HUNT_STOP_VI=0   full catalog (default here)
  GREED_HUNT_ONLY=sh|syn|all
  GREED_HUNT_WORKERS=N
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "greed_coop_mcts" / "checkpoints" / "facn_k_v1.pt"
EXPORTS = ROOT / "greed_coop_mcts" / "map_exports_synth"
OUT_DIR = ROOT / "greed_coop_mcts" / "results"
OUT_SH = OUT_DIR / "sh01_40_q6.jsonl"
OUT_SYN = OUT_DIR / "vi_hunt_stop10_v14.jsonl"
SUMMARY = OUT_DIR / "hunt_full_q6_summary.json"

WALL_SYN = 700.0
SIM_SYN = 80000
WALL_SH = 700.0
SIM_SH = 80000
STOP_VI = 0


def _base_env(*, skip_traj: bool) -> None:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["GREED_SKIP_TRAJ"] = "1" if skip_traj else "0"
    os.environ["GREED_LIVELOCK_MODE"] = "full"
    os.environ["GREED_FACN_CKPT"] = str(CKPT)
    os.environ["GREED_MONO_LANE"] = "1"
    os.environ["GREED_DEADEND_TUBE"] = "1"
    os.environ["GREED_STICKY_BAN_DECAY"] = "1"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


def _label(r: dict, err: str | None) -> tuple[str, int, int, bool]:
    mot = int(r.get("n_illegal_motion") or 0)
    coll = int(r.get("n_collisions") or 0)
    swap = int(r.get("n_swaps") or 0)
    wall_hits = int(r.get("n_hard_wall") or 0)
    if "validate_ok" in r:
        valid = bool(r.get("validate_ok")) and err is None
    else:
        valid = mot == 0 and coll == 0 and swap == 0 and wall_hits == 0 and err is None
    # Strict compliance: no motion/collision/swap/wall faults.
    valid = valid and mot == 0 and coll == 0 and swap == 0 and wall_hits == 0
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    if err:
        lab = "ERROR"
    elif valid and done == total and total > 0:
        lab = "OK"
    elif valid:
        lab = "VALID_INCOMPLETE"
    else:
        lab = "INVALID"
    return lab, done, total, valid


def run_sh(slot: int) -> dict:
    _base_env(skip_traj=False)
    from greed_coop_mcts.solve import solve

    t0 = time.perf_counter()
    try:
        r = solve(
            int(slot),
            policy="rrsc",
            use_facn=True,
            wall_timeout=float(WALL_SH),
            max_sim_time=int(SIM_SH),
            device="cpu",
        )
        err = None
    except Exception as exc:  # noqa: BLE001
        r = {}
        err = f"{type(exc).__name__}: {exc}"
    lab, done, total, valid = _label(r, err)
    return {
        "kind": "SH",
        "label": lab,
        "id": f"SH{slot:02d}",
        "slot": slot,
        "done": done,
        "total": total,
        "sim": r.get("sim_time"),
        "wall": round(time.perf_counter() - t0, 2),
        "validate_ok": valid,
        "validate_summary": r.get("validate_summary"),
        "validate_mode": r.get("validate_mode"),
        "mot": int(r.get("n_illegal_motion") or 0),
        "coll": int(r.get("n_collisions") or 0),
        "swap": int(r.get("n_swaps") or 0),
        "hard_wall": int(r.get("n_hard_wall") or 0),
        "err": err,
    }


def run_syn(idx: int) -> dict:
    _base_env(skip_traj=True)
    from greed_coop_mcts.solve import solve
    from greed_coop_mcts.synth_maps.generate import load_synth_meta

    t0 = time.perf_counter()
    meta = dict(load_synth_meta(idx))
    meta["n_tasks"] = 100
    try:
        r = solve(
            idx,
            meta=meta,
            policy="rrsc",
            use_facn=True,
            wall_timeout=float(WALL_SYN),
            max_sim_time=int(SIM_SYN),
            device="cpu",
        )
        err = None
    except Exception as exc:  # noqa: BLE001
        r = {}
        err = f"{type(exc).__name__}: {exc}"
    lab, done, total, valid = _label(r, err)
    return {
        "kind": "SYN",
        "label": lab,
        "id": f"SYN_{idx:05d}",
        "done": done,
        "total": total,
        "sim": r.get("sim_time"),
        "wall": round(time.perf_counter() - t0, 2),
        "validate_ok": valid,
        "validate_summary": r.get("validate_summary"),
        "validate_mode": r.get("validate_mode"),
        "mot": int(r.get("n_illegal_motion") or 0),
        "coll": int(r.get("n_collisions") or 0),
        "swap": int(r.get("n_swaps") or 0),
        "hard_wall": int(r.get("n_hard_wall") or 0),
        "err": err,
    }


def all_syn_ids() -> list[int]:
    ids = []
    for p in EXPORTS.glob("SYN_*.json"):
        try:
            ids.append(int(p.stem.split("_")[1]))
        except Exception:
            pass
    return sorted(set(ids))


def _drain(
    jobs: list,
    runner,
    out_path: Path,
    *,
    workers: int,
    stop_vi: int,
    tag: str,
) -> dict:
    if out_path.is_file():
        out_path.unlink()
    n_ok = n_vi = n_inv = n_err = 0
    vi_ids: list[str] = []
    inv_ids: list[str] = []
    err_ids: list[str] = []
    finished = 0
    stop = False
    early = stop_vi > 0
    print(
        f"[{tag}] workers={workers} n={len(jobs)} stop_vi="
        f"{stop_vi if early else 'off'} out={out_path.name}",
        flush=True,
    )
    t0 = time.perf_counter()
    with out_path.open("a", encoding="utf-8") as out, ProcessPoolExecutor(
        max_workers=workers
    ) as ex:
        wave = max(workers * 2, 16)
        cursor = 0
        while cursor < len(jobs) and not stop:
            batch = jobs[cursor : cursor + wave]
            cursor += len(batch)
            futs = {ex.submit(runner, j): j for j in batch}
            for fut in as_completed(futs):
                row = fut.result()
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                finished += 1
                lab = row["label"]
                if lab == "OK":
                    n_ok += 1
                elif lab == "VALID_INCOMPLETE":
                    n_vi += 1
                    vi_ids.append(row["id"])
                elif lab == "INVALID":
                    n_inv += 1
                    inv_ids.append(row["id"])
                else:
                    n_err += 1
                    err_ids.append(row["id"])
                if lab != "OK" or finished % 25 == 0 or finished == len(jobs):
                    print(
                        f"[{tag} {finished}/{len(jobs)}] {lab} {row['id']} "
                        f"done={row['done']}/{row['total']} wall={row['wall']} "
                        f"ok={n_ok} vi={n_vi} inv={n_inv} err={n_err}",
                        flush=True,
                    )
                if early and n_vi >= stop_vi:
                    stop = True
                    print(f"[{tag}] STOP vi={n_vi} ids={vi_ids}", flush=True)
                    break
            if stop:
                for fut in futs:
                    fut.cancel()
                break
    return {
        "tag": tag,
        "finished": finished,
        "total_jobs": len(jobs),
        "ok": n_ok,
        "valid_incomplete": n_vi,
        "invalid": n_inv,
        "error": n_err,
        "vi_ids": vi_ids,
        "invalid_ids": inv_ids,
        "error_ids": err_ids,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "jsonl": str(out_path),
        "stopped_early": stop,
    }


def main() -> int:
    only = str(os.environ.get("GREED_HUNT_ONLY", "all")).strip().lower()
    workers = int(
        os.environ.get(
            "GREED_HUNT_WORKERS",
            str(max(4, (os.cpu_count() or 8) // 2)),
        )
    )
    stop_vi = int(os.environ.get("GREED_HUNT_STOP_VI", str(STOP_VI)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    parts: dict = {
        "wall_sh": WALL_SH,
        "wall_syn": WALL_SYN,
        "sim": SIM_SYN,
        "workers": workers,
        "stop_vi": stop_vi,
        "q6": True,
    }
    if only in ("all", "sh"):
        parts["sh"] = _drain(
            list(range(1, 41)),
            run_sh,
            OUT_SH,
            workers=min(workers, 8),
            stop_vi=0,
            tag="SH01-40",
        )
    if only in ("all", "syn"):
        parts["syn"] = _drain(
            all_syn_ids(),
            run_syn,
            OUT_SYN,
            workers=workers,
            stop_vi=stop_vi,
            tag="SYN10k",
        )
    # Combined verdict
    sh = parts.get("sh") or {}
    syn = parts.get("syn") or {}
    parts["verdict"] = {
        "sh_all_ok": bool(sh) and sh.get("ok") == 40 and sh.get("invalid", 1) == 0,
        "syn_all_ok": bool(syn)
        and syn.get("ok") == syn.get("finished")
        and syn.get("valid_incomplete", 1) == 0
        and syn.get("invalid", 1) == 0
        and syn.get("error", 1) == 0,
        "sh_fail": (sh.get("vi_ids") or [])
        + (sh.get("invalid_ids") or [])
        + (sh.get("error_ids") or []),
        "syn_fail": (syn.get("vi_ids") or [])
        + (syn.get("invalid_ids") or [])
        + (syn.get("error_ids") or []),
    }
    SUMMARY.write_text(json.dumps(parts, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SUMMARY", json.dumps(parts["verdict"], ensure_ascii=False), flush=True)
    print(f"wrote {SUMMARY}", flush=True)
    ok = True
    if only in ("all", "sh"):
        ok = ok and bool(parts["verdict"]["sh_all_ok"])
    if only in ("all", "syn"):
        ok = ok and bool(parts["verdict"]["syn_all_ok"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
