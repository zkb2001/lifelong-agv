import json
from pathlib import Path
from greed_coop_mcts.synth_maps.generate import load_synth_meta
from greed_coop_mcts.rule_obs import seal_ghost_border

def load(idx):
    meta=load_synth_meta(idx)
    mj=meta['map_json']
    if isinstance(mj,str): mj=json.loads(Path(mj).read_text(encoding='utf-8'))
    walls=set((int(o['x']),int(o['y'])) if isinstance(o,dict) else (int(o[0]),int(o[1])) for o in mj['extra_obstacles'])
    stations=set()
    for d in mj.get('dropoffs') or []: stations.add((int(d['x']),int(d['y'])))
    for p in mj.get('pickups') or []: stations.add((int(p['x']),int(p['y'])))
    return seal_ghost_border(walls), stations, mj

blocked,stations,mj=load(10079)
print('Beijing', [d for d in mj['dropoffs'] if d['name']=='Beijing'])
for c in [(13,14),(14,14),(15,14),(15,13),(15,12),(16,12),(15,15),(12,14),(13,13),(14,13),(16,13),(16,14)]:
    tags=[]
    if c in blocked: tags.append('BLK')
    if c in stations: tags.append('STN')
    print(c, ','.join(tags) or 'free')

# 10071 jam
blocked,stations,mj=load(10071)
print('---10071 Hangzhou', [d for d in mj['dropoffs'] if d['name']=='Hangzhou'])
for c in [(5,1),(6,1),(6,2),(6,3),(6,4),(5,3),(5,4),(4,4),(7,2),(7,3),(4,1),(3,1)]:
    tags=[]
    if c in blocked: tags.append('BLK')
    if c in stations: tags.append('STN')
    print(c, ','.join(tags) or 'free')
