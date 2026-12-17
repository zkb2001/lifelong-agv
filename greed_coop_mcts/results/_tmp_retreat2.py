import json
from pathlib import Path
from greed_coop_mcts.synth_maps.generate import load_synth_meta
from greed_coop_mcts.rule_obs import seal_ghost_border
meta=load_synth_meta(10071)
mj=json.loads(Path(meta['map_json']).read_text(encoding='utf-8'))
walls=set((int(o['x']),int(o['y'])) if isinstance(o,dict) else (int(o[0]),int(o[1])) for o in mj['extra_obstacles'])
blocked=seal_ghost_border(walls)
for c in [(6,1),(5,1),(6,0),(7,1),(4,1),(5,2),(6,2),(3,1),(3,2),(4,2),(2,1),(1,1),(1,2)]:
    print(c, 'BLK' if c in blocked else 'free', 'WALL' if c in walls else '')
# connectivity from (6,3) pocket to outside without going through agents
print('neighbors of (6,1)', [(n, 'BLK' if n in blocked else 'ok') for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)) for n in [(6+dx,1+dy)]])
print('neighbors of (5,1)', [(n, 'BLK' if n in blocked else 'ok') for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)) for n in [(5+dx,1+dy)]])
