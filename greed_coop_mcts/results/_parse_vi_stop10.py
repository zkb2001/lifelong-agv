import json
from pathlib import Path

p = Path(__file__).with_name("vi_diag_stop10_probe.jsonl")
rows = []
for ln in p.read_text(encoding="utf-8").splitlines():
    if ln.strip():
        rows.append(json.loads(ln))
by = {}
for r in rows:
    by[r["id"]] = r
order = [
    "SYN_10361",
    "SYN_10613",
    "SYN_11260",
    "SYN_12258",
    "SYN_10096",
    "SYN_10402",
    "SYN_11059",
    "SYN_11240",
    "SYN_11236",
    "SYN_11344",
]
hdr = (
    f"{'id':12} {'done':4} {'sim':5} {'wall':5} {'cluster':22} "
    f"{'ON':3} {'OFF':3} {'LTH':3} {'EU':3} {'MP':3} "
    f"{'tube':5} {'cor':4} {'same':4} freeze  blocker"
)
print(hdr)
for i in order:
    r = by.get(i)
    if not r:
        print(i, "MISSING")
        continue
    print(
        f"{r['id']:12} {r['done']:4} {r['sim']:5} {r['wall']:5} "
        f"{r['cluster']:22} {r['serial_on_n']:3} {r['serial_off_n']:3} "
        f"{r['last_task_n']:3} {r['endgame_unstuck_n']:3} {r['mid_pack_n']:3} "
        f"{r['tube_squat_n']:5} {r['mid_corridor_n']:4} {r['mid_same_dest_n']:4} "
        f"{str(r.get('freeze_t')):7} {r.get('blocker_hint', '')}"
    )

print("\n--- dense ---")
for i in order:
    print(i, by[i].get("dense_line", ""))

print("\n--- OFF ---")
for i in order:
    print(i, by[i].get("serial_off_reasons"))

print("\n--- LTH / EU / MP ---")
for i in order:
    r = by[i]
    print(i)
    print("  LTH", r.get("last_task_sample")[:3])
    print("  EU ", r.get("endgame_unstuck_sample")[:3])
    print("  MP ", r.get("mid_pack_sample")[:3])
    print("  ON ", r.get("serial_on_reasons")[:4])

print("\n--- dbg ---")
for i in order:
    print("====", i)
    src = by[i].get("dbg_at_99") or by[i].get("last_dbg") or []
    for ln in src[-4:]:
        print(" ", ln)

# write compact summary json
out = []
for i in order:
    r = by[i]
    out.append(
        {
            "id": r["id"],
            "done": r["done"],
            "sim": r["sim"],
            "wall": r["wall"],
            "cluster": r["cluster"],
            "dense": r.get("dense_line"),
            "serial_on_n": r["serial_on_n"],
            "serial_off_n": r["serial_off_n"],
            "last_task_n": r["last_task_n"],
            "endgame_unstuck_n": r["endgame_unstuck_n"],
            "mid_pack_n": r["mid_pack_n"],
            "tube_squat_n": r["tube_squat_n"],
            "mid_corridor_n": r["mid_corridor_n"],
            "mid_same_dest_n": r["mid_same_dest_n"],
            "freeze_t": r.get("freeze_t"),
            "blocker_hint": r.get("blocker_hint"),
            "serial_off_reasons": r.get("serial_off_reasons"),
            "serial_on_reasons": r.get("serial_on_reasons"),
            "last_task_sample": (r.get("last_task_sample") or [])[:3],
            "last_dbg": (r.get("dbg_at_99") or r.get("last_dbg") or [])[-3:],
        }
    )
Path(__file__).with_name("vi_diag_stop10_compact.json").write_text(
    json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
)
print("\nwrote compact")
