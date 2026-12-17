import csv
import json
from pathlib import Path

from greed_coop_mcts.paths import MAP_EXPORTS_SYNTH
from greed_coop_mcts.pgcp import near_pad_deg2_count
from greed_coop_mcts.rule_obs import seal_ghost_border
from greed_coop_mcts.scenario import load_slot_meta


def stats_from_json(jpath: Path) -> dict:
    d = json.loads(Path(jpath).read_text(encoding="utf-8"))
    obs = set(tuple(p) for p in (d.get("extra_obstacles") or []))
    pickups = [(int(p["x"]), int(p["y"])) for p in d.get("pickups") or []]
    drops = [(int(p["x"]), int(p["y"])) for p in d.get("dropoffs") or []]
    stations = set(pickups) | set(drops)
    walls = set(obs) - stations
    station_blocked = seal_ghost_border(walls | stations)
    n_interior = sum(
        1 for c in station_blocked if 1 <= c[0] <= 20 and 1 <= c[1] <= 20
    )
    near = near_pad_deg2_count(station_blocked, set(drops))
    return {
        "n_agvs": int(d.get("n_agvs") or 0),
        "n_obs": len(obs),
        "n_drop": len(drops),
        "interior_blocked": n_interior,
        "near_pad_deg2": near,
        "n_free_approx": 400 - n_interior,
        "regime": str(d.get("regime") or ""),
    }


def main() -> None:
    print("=== SH01-20 ===")
    for s in range(1, 21):
        m = load_slot_meta(s)
        st = stats_from_json(Path(m["map_json"]))
        with open(m["position_csv"], newline="", encoding="utf-8") as f:
            n_agv = sum(
                1
                for r in csv.DictReader(f)
                if str(r.get("type", "")).lower() == "agv"
            )
        print(
            f"SH{s:02d}: agv={n_agv} obs={st['n_obs']} drop={st['n_drop']} "
            f"pack={st['interior_blocked']} near2={st['near_pad_deg2']} "
            f"free~={st['n_free_approx']}"
        )

    syn = sorted(MAP_EXPORTS_SYNTH.glob("*.json"))
    print("n_synth_json", len(syn))
    hard = []
    for j in syn:
        st = stats_from_json(j)
        st["id"] = j.stem
        if st["regime"] == "hard" or st["n_obs"] >= 101 or st["interior_blocked"] >= 110:
            hard.append(st)
    print("hard-ish total", len(hard), "/", len(syn))
    if hard:
        for key in (
            "n_obs",
            "interior_blocked",
            "near_pad_deg2",
            "n_agvs",
            "n_free_approx",
        ):
            vals = [h[key] for h in hard]
            print(
                key,
                "min",
                min(vals),
                "max",
                max(vals),
                "mean",
                round(sum(vals) / len(vals), 1),
            )


if __name__ == "__main__":
    main()
