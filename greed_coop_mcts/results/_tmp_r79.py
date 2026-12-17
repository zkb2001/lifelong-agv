import json
from pathlib import Path
from greed_coop_mcts.synth_maps.generate import load_synth_meta
from greed_coop_mcts.rule_obs import seal_ghost_border
meta=load_synth_meta(10079)
mj=json.loads(Path(meta['map_json']).read_text(encoding='utf-8'))
walls=set((int(o['x']),int(o['y'])) if isinstance(o,dict) else (int(o[0]),int(o[1])) for o in mj['extra_obstacles'])
blocked=seal_ghost_border(walls)
for c in [(15,14),(14,14),(13,14),(15,13),(15,15),(14,13),(16,14),(14,15)]:
    print(c, 'BLK' if c in blocked else 'free')
