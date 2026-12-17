"""DEPRECATED: free-explore assign-RL loop (collapsed: timeout ↑ on val).

Frozen — do not run as the default AI path. Prefer D-TP/DAD rules +
assign_rank residual + FACN urgent fine-tune. Opt-in with --force-deprecated.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "greed_coop_mcts" / "results" / "ablation"
LOOP_LOG = OUT / "assign_rl_loop.json"


def _run(cmd: list[str]) -> int:
    print(f"[loop] $ {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, cwd=str(ROOT))
    return int(p.returncode)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--force-deprecated",
        action="store_true",
        help="required: assign-RL loop is frozen; pass to override",
    )
    ap.add_argument("--max-rounds", type=int, default=12)
    ap.add_argument("--train-epochs", type=int, default=6)
    ap.add_argument("--batch-maps", type=int, default=16)
    ap.add_argument("--train-workers", type=int, default=4)
    ap.add_argument("--val-n", type=int, default=120)
    ap.add_argument("--val-workers", type=int, default=6)
    ap.add_argument("--val-seed", type=int, default=0)
    ap.add_argument("--skip-initial-val", action="store_true")
    ap.add_argument(
        "--target",
        type=float,
        default=0.20,
        help="relative timeout_rate reduction vs rule baseline",
    )
    ap.add_argument(
        "--python",
        type=str,
        default="",
        help="python executable (default: agv-ml if present, else sys.executable)",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="update device; cpu recommended (rollouts dominate; cuda Adam fragile here)",
    )
    args = ap.parse_args()
    if not bool(args.force_deprecated):
        print(
            "[loop] REFUSED: assign-RL self-explore is frozen (val timeout "
            "worsened). Use rule D-TP/DAD + assign_rank. "
            "Override with --force-deprecated only for research.",
            flush=True,
        )
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    agv_py = Path(r"D:\condaEnvs\condaEnvs\agv-ml\python.exe")
    if str(args.python).strip():
        py = str(args.python).strip()
    elif agv_py.is_file():
        py = str(agv_py)
    else:
        py = sys.executable
    print(f"[loop] python={py} device={args.device}", flush=True)
    hist: list[dict] = []
    if LOOP_LOG.is_file():
        try:
            hist = json.loads(LOOP_LOG.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            hist = []

    for rnd in range(1, int(args.max_rounds) + 1):
        t0 = time.perf_counter()
        # Validate current ckpt first (unless first round + skip).
        do_val = not (rnd == 1 and args.skip_initial_val)
        summary = None
        if do_val:
            rc = _run(
                [
                    py,
                    "-m",
                    "greed_coop_mcts.results._bench_assign_rl_val",
                    "--n",
                    str(int(args.val_n)),
                    "--seed",
                    str(int(args.val_seed)),
                    "--workers",
                    str(int(args.val_workers)),
                    "--wall",
                    "150",
                    "--sim",
                    "20000",
                ]
            )
            sp = OUT / "assign_rl_val_summary.json"
            if sp.is_file():
                summary = json.loads(sp.read_text(encoding="utf-8"))
            rel = float((summary or {}).get("rel_timeout_reduction") or 0.0)
            hit = bool(rel >= float(args.target))
            row = {
                "round": rnd,
                "phase": "val",
                "rel": rel,
                "hit": hit,
                "rule": (summary or {}).get("rule"),
                "assign_rl": (summary or {}).get("assign_rl"),
                "rc": rc,
                "wall": round(time.perf_counter() - t0, 1),
            }
            hist.append(row)
            LOOP_LOG.write_text(json.dumps(hist, indent=2), encoding="utf-8")
            print(
                f"[loop] round={rnd} rel={rel:.1%} target={float(args.target):.0%} "
                f"hit={hit}",
                flush=True,
            )
            if hit:
                print("[loop] TARGET REACHED — stop exploring", flush=True)
                return 0

        # Self-explore with strong BC first (must not regress vs rule), then loosen.
        ent = 0.02 if rnd <= 4 else 0.01
        temp = 1.05 if rnd <= 4 else 1.0
        bc = 2.0 if rnd <= 3 else (1.0 if rnd <= 6 else 0.4)
        blend = 2.0 if rnd <= 3 else (1.2 if rnd <= 6 else 0.5)
        cur = "easy,easy,mid,mid,hard,hard"
        t1 = time.perf_counter()
        cmd = [
            py,
            "-m",
            "greed_coop_mcts.train_assign_rl",
            "--epochs",
            str(int(args.train_epochs)),
            "--batch-maps",
            str(int(args.batch_maps)),
            "--workers",
            str(int(args.train_workers)),
            "--wall",
            "80",
            "--sim",
            "10000",
            "--skip-inject",
            "--ent-coef",
            str(ent),
            "--bc-coef",
            str(bc),
            "--rule-blend",
            str(blend),
            "--temperature",
            str(temp),
            "--curriculum",
            cur,
            "--seed",
            str(1000 + rnd),
            "--device",
            str(args.device),
        ]
        if rnd == 1:
            cmd.append("--reinit")
        rc_tr = _run(cmd)
        hist.append(
            {
                "round": rnd,
                "phase": "train",
                "ent": ent,
                "bc": bc,
                "rule_blend": blend,
                "temperature": temp,
                "curriculum": cur,
                "rc": rc_tr,
                "wall": round(time.perf_counter() - t1, 1),
            }
        )
        LOOP_LOG.write_text(json.dumps(hist, indent=2), encoding="utf-8")
        if int(rc_tr) != 0:
            print(
                f"[loop] train rc={rc_tr} — retry once on cpu fallback",
                flush=True,
            )
            cmd_cpu = [c for c in cmd if c != "--reinit"]
            # force cpu
            if "--device" in cmd_cpu:
                i = cmd_cpu.index("--device")
                if i + 1 < len(cmd_cpu):
                    cmd_cpu[i + 1] = "cpu"
            rc_tr = _run(cmd_cpu)
            hist.append(
                {
                    "round": rnd,
                    "phase": "train_cpu_fallback",
                    "rc": rc_tr,
                    "wall": round(time.perf_counter() - t1, 1),
                }
            )
            LOOP_LOG.write_text(json.dumps(hist, indent=2), encoding="utf-8")

    # Final val
    _run(
        [
            py,
            "-m",
            "greed_coop_mcts.results._bench_assign_rl_val",
            "--n",
            str(int(args.val_n)),
            "--seed",
            str(int(args.val_seed)),
            "--workers",
            str(int(args.val_workers)),
        ]
    )
    sp = OUT / "assign_rl_val_summary.json"
    summary = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else {}
    rel = float(summary.get("rel_timeout_reduction") or 0.0)
    print(f"[loop] finished max_rounds rel={rel:.1%} hit={rel >= float(args.target)}", flush=True)
    return 0 if rel >= float(args.target) else 2


if __name__ == "__main__":
    raise SystemExit(main())
