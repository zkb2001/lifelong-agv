import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "ablation" / "syn10k_urgent.jsonl"
NEW = ROOT / "ablation" / "syn10k_urgent_v2.jsonl"


def load(p: Path) -> dict:
    rows = {}
    if not p.is_file():
        return rows
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("err"):
            continue
        rows[int(r["idx"])] = r
    return rows


def agg(ids, src):
    by = defaultdict(list)
    for i in ids:
        r = src[i]
        by[str(r.get("regime") or "?")].append(r)
        by["ALL"].append(r)
    out = {}
    for k, rs in by.items():
        nu = sum(int(r.get("n_urgent") or 0) for r in rs)
        nto = sum(int(r.get("n_urgent_timeout") or 0) for r in rs)
        sot = sum(int(r.get("urgent_sum_overtime") or 0) for r in rs)
        out[k] = {
            "n": len(rs),
            "to": round(nto / nu, 6) if nu else 0.0,
            "avg_ot": round(sot / nto, 2) if nto else 0.0,
            "nu": nu,
            "nto": nto,
        }
    return out


def main() -> None:
    old = load(OLD)
    new = load(NEW)
    common = sorted(set(old) & set(new))
    print(f"overlap={len(common)} new_done={len(new)} old={len(old)}")
    ao = agg(common, old)
    an = agg(common, new)
    for reg in ("easy", "mid", "hard", "ALL"):
        if reg not in ao:
            continue
        o, n = ao[reg], an[reg]
        d = n["to"] - o["to"]
        print(
            f"{reg}: maps={o['n']} to {o['to']:.4f}->{n['to']:.4f} "
            f"(delta={d:+.4f}) ot {o['avg_ot']}->{n['avg_ot']}"
        )
    imp = wors = same = 0
    for i in common:
        do = float(old[i].get("urgent_timeout_rate") or 0)
        dn = float(new[i].get("urgent_timeout_rate") or 0)
        if dn < do - 1e-9:
            imp += 1
        elif dn > do + 1e-9:
            wors += 1
        else:
            same += 1
    print(f"per-map: improve={imp} worse={wors} same={same}")


if __name__ == "__main__":
    main()
