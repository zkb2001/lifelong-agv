import json
from pathlib import Path
from greed_coop_mcts.synth_maps.generate import load_synth_meta
from greed_coop_mcts.rule_obs import seal_ghost_border

meta=load_synth_meta(10071)
mj=meta['map_json']
if isinstance(mj,str):
    mj=json.loads(Path(mj).read_text(encoding='utf-8'))
walls=set()
for o in mj.get('extra_obstacles') or []:
    if isinstance(o,dict): walls.add((int(o['x']),int(o['y'])))
    else: walls.add((int(o[0]),int(o[1])))
stations=set()
for d in mj.get('dropoffs') or []:
    stations.add((int(d['x']),int(d['y'])))
for p in mj.get('pickups') or []:
    stations.add((int(p['x']),int(p['y'])))
# also check how solve loads walls
print('n extra', len(walls), 'stations', sorted(stations))
blocked=seal_ghost_border(set(walls))
for c in [(5,5),(4,3),(5,2),(3,4),(4,5),(7,1),(8,2),(7,4),(6,5),(6,4)]:
    print(c, 'WALL' if c in walls else 'STN' if c in stations else 'free', 'in_move_blk' if c in blocked else '')
