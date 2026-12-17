"""Compare current SH01-40 retest vs FULL / noFACN / FACN (sim + wall)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

FULL = {
    1: 965,
    2: 2021,
    3: 4440,
    4: 1053,
    5: 1616,
    6: 2024,
    7: 3897,
    8: 1320,
    9: 1337,
    10: 2215,
    11: 2384,
    12: 1558,
    13: 832,
    14: 1216,
    15: 2523,
    16: 1643,
    17: 2395,
    18: 1711,
    19: 1446,
    20: 947,
}


def _rows_from_summary(path: Path) -> dict[int, dict]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("rows") or []
    out: dict[int, dict] = {}
    for r in rows:
        try:
            out[int(r["slot"])] = r
        except Exception:
            continue
    return out


def _sim(r: dict | None) -> int | None:
    if not r:
        return None
    v = r.get("sim_time", r.get("sim"))
    return None if v is None else int(v)


def _wall(r: dict | None) -> float | None:
    if not r:
        return None
    v = r.get("wall_seconds", r.get("wall"))
    return None if v is None else float(v)


def _ok(r: dict | None) -> bool:
    if not r:
        return False
    if "ok" in r:
        return bool(r["ok"])
    done = int(r.get("tasks_completed") or 0)
    total = int(r.get("tasks_total") or 100)
    return bool(r.get("validate_ok")) and done == total


def main() -> int:
    cur = _rows_from_summary(ROOT / "sh01_40_post_refactor_summary.json")
    if not cur:
        # fallback jsonl
        jl = ROOT / "sh01_40_post_refactor.jsonl"
        if jl.is_file():
            for line in jl.open(encoding="utf-8"):
                r = json.loads(line)
                cur[int(r["slot"])] = r
    nofacn = _rows_from_summary(ROOT / "summary_nofacn_40.json")
    facn = _rows_from_summary(ROOT / "summary_facn_40.json")

    lines = [
        "# SH01–40：当前方法 vs 其他方法（sim / wall）",
        "",
        "- **当前**: 拆分后 `rrsc+FACN`（`sh01_40_post_refactor`）",
        "- **noFACN**: 历史 `summary_nofacn_40.json`（同栈关 FACN）",
        "- **FACN旧**: 历史 `summary_facn_40.json`",
        "- **FULL**: 竞赛先验 sim（仅 SH01–20，无 wall）",
        "",
        "## 逐图",
        "",
        "| Slot | 当前 sim | 当前 wall | noFACN sim | noFACN wall | FACN旧 sim | FACN旧 wall | FULL sim | Δsim vs FULL | Δsim vs noFACN | Δwall vs noFACN | ok |",
        "|------|----------|-----------|------------|-------------|------------|-------------|----------|--------------|----------------|-----------------|----|",
    ]

    cur_sims, cur_walls = [], []
    nf_sims, nf_walls = [], []
    fa_sims, fa_walls = [], []
    full_paired = []
    n_ok = 0

    for s in range(1, 41):
        c, n, f = cur.get(s), nofacn.get(s), facn.get(s)
        cs, cw = _sim(c), _wall(c)
        ns, nw = _sim(n), _wall(n)
        fs, fw = _sim(f), _wall(f)
        full = FULL.get(s)
        ok = _ok(c)
        n_ok += int(ok)
        if ok and cs is not None:
            cur_sims.append(cs)
        if ok and cw is not None:
            cur_walls.append(cw)
        if _ok(n) and ns is not None:
            nf_sims.append(ns)
        if _ok(n) and nw is not None:
            nf_walls.append(nw)
        if _ok(f) and fs is not None:
            fa_sims.append(fs)
        if _ok(f) and fw is not None:
            fa_walls.append(fw)

        d_full = (cs - full) if (cs is not None and full is not None) else None
        d_ns = (cs - ns) if (cs is not None and ns is not None) else None
        d_nw = (cw - nw) if (cw is not None and nw is not None) else None
        if d_full is not None:
            full_paired.append(d_full)

        lines.append(
            f"| SH{s:02d} | {cs if cs is not None else '—'} | "
            f"{cw if cw is not None else '—'} | "
            f"{ns if ns is not None else '—'} | "
            f"{nw if nw is not None else '—'} | "
            f"{fs if fs is not None else '—'} | "
            f"{fw if fw is not None else '—'} | "
            f"{full if full is not None else '—'} | "
            f"{(f'{d_full:+d}' if d_full is not None else '—')} | "
            f"{(f'{d_ns:+d}' if d_ns is not None else '—')} | "
            f"{(f'{d_nw:+.2f}' if d_nw is not None else '—')} | "
            f"{'Y' if ok else 'N'} |"
        )

    def avg(xs):
        return round(sum(xs) / len(xs), 2) if xs else None

    lines += [
        "",
        "## 汇总",
        "",
        f"- 当前 VALID 100/100: **{n_ok}/40**",
        f"- 当前 avg sim: **{avg(cur_sims)}**  | avg wall: **{avg(cur_walls)}s** | sum wall: **{round(sum(cur_walls),2) if cur_walls else None}s**",
        f"- noFACN avg sim: **{avg(nf_sims)}** | avg wall: **{avg(nf_walls)}s**",
        f"- FACN旧 avg sim: **{avg(fa_sims)}** | avg wall: **{avg(fa_walls)}s**",
    ]
    if full_paired:
        lines.append(
            f"- SH01–20 avg Δsim vs FULL: **{round(sum(full_paired)/len(full_paired),1)}** "
            f"(n={len(full_paired)})"
        )
    if cur_sims and nf_sims and len(cur_sims) == 40 and len(nf_sims) == 40:
        lines.append(
            f"- avg Δsim (当前−noFACN): **{round(avg(cur_sims)-avg(nf_sims),1)}**"
        )
    if cur_walls and nf_walls:
        lines.append(
            f"- avg Δwall (当前−noFACN): **{round(avg(cur_walls)-avg(nf_walls),2)}s**"
        )

    out = ROOT / "SH01_40_METHOD_COMPARE.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}", flush=True)
    print(
        json.dumps(
            {
                "ok": n_ok,
                "avg_sim_now": avg(cur_sims),
                "avg_wall_now": avg(cur_walls),
                "avg_sim_nofacn": avg(nf_sims),
                "avg_wall_nofacn": avg(nf_walls),
                "avg_sim_facn_old": avg(fa_sims),
                "avg_wall_facn_old": avg(fa_walls),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
