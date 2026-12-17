import json
from pathlib import Path

p = Path(__file__).with_name("vi_diag_v2_probe.jsonl")
rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
by = {}
for r in rows:
    by[(r["id"], r.get("tag"))] = r

print("=== DEFAULT ALL 10 ===")
hdr = (
    "id done sim freeze adv evac fb eu eON son soff ghost multi_fb "
    "npos nxt cluster"
)
print(hdr)
for id_ in [
    "SYN_10096",
    "SYN_10402",
    "SYN_11236",
    "SYN_11240",
    "SYN_11605",
    "SYN_11987",
    "SYN_12258",
    "SYN_12520",
    "SYN_13189",
    "SYN_13487",
]:
    r = by.get((id_, "default"))
    if not r:
        print(id_, "MISSING")
        continue
    print(
        id_,
        r.get("done"),
        r.get("sim"),
        r.get("freeze_t"),
        r.get("last_task_adv_n"),
        r.get("last_evac_n"),
        r.get("last_fb_n"),
        r.get("endgame_unstuck_n"),
        r.get("endgame_on_n"),
        r.get("serial_on_n"),
        r.get("serial_off_n"),
        r.get("ghost"),
        r.get("multi_fb"),
        len(r.get("pos_set_99") or []),
        "/".join(r.get("nxt_set_99") or []),
        r.get("cluster"),
    )
    print("  hint:", r.get("blocker_hint"))
    print("  pads:", (r.get("dbg_at_99_tail") or [""])[-1][:180])

print("\n=== ABLATION ===")
for id_ in ["SYN_10096", "SYN_11240", "SYN_12258"]:
    for tag in ["default", "hold0", "fb200"]:
        r = by.get((id_, tag))
        if not r:
            print(id_, tag, "MISSING")
            continue
        print(
            id_,
            tag,
            "done=",
            r.get("done"),
            "sim=",
            r.get("sim"),
            "adv=",
            r.get("last_task_adv_n"),
            "evac=",
            r.get("last_evac_n"),
            "fb=",
            r.get("last_fb_n"),
            "eu=",
            r.get("endgame_unstuck_n"),
            "eON=",
            r.get("endgame_on_n"),
            "cluster=",
            r.get("cluster"),
        )
        print("  off:", (r.get("serial_off_sample") or [])[:6])
        print("  fb :", (r.get("last_fb_sample") or [])[:4])
        print("  eu :", (r.get("endgame_unstuck_sample") or [])[:4])
        print("  hint:", r.get("blocker_hint"))

# Why fb never fires: inspect event density vs since
print("\n=== HOLD AGE HYPOTHESIS ===")
for id_ in ["SYN_10096", "SYN_11240", "SYN_12258"]:
    r = by[(id_, "default")]
    print(id_, "stuck from last dbg:", (r.get("dbg_at_99_tail") or [""])[-1])
    # event kinds counts
    from collections import Counter

    c = Counter(e["kind"] for e in (r.get("event_tail") or []))
    print("  event_tail kinds:", dict(c))
    print("  event_tail last 15:", (r.get("event_tail") or [])[-15:])
