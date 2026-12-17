import json
from pathlib import Path
from greed_coop_mcts.synth_maps.generate import load_synth_meta
from greed_coop_mcts.rule_obs import seal_ghost_border

meta=load_synth_meta(10071)
mj=meta['map_json']
if not isinstance(mj,dict):
    mj=json.loads(Path(mj).read_text() if isinstance(mj,str) and Path(mj).exists() else mj)
print('map_json keys', mj.keys() if isinstance(mj,dict) else type(mj))
# try find stations
for k in ('stations','dropoffs','destinations','Unload','unload','cities'):
    if isinstance(mj,dict) and k in mj:
        print(k, mj[k])
# load via same path as solve
from greed_coop_mcts import solve as S
import inspect
# read dropoffs construction from solve by executing load pieces
from greed_coop_mcts.synth_maps.generate import load_synth_scenario
try:
    sc=load_synth_scenario(10071)
    print('scenario', type(sc), getattr(sc,'keys',lambda:None)())
except Exception as e:
    print('no load_synth_scenario', e)

# parse map file
p=Path(meta['map_json']) if isinstance(meta['map_json'],str) else None
if p and p.exists():
    data=json.loads(p.read_text(encoding='utf-8'))
    print('file keys', data.keys())
    for k,v in data.items():
        if isinstance(v,(list,dict)) and k.lower() in ('stations','dropoffs','destinations','agv','walls') or 'station' in k.lower() or 'dest' in k.lower():
            print(k, str(v)[:300])
