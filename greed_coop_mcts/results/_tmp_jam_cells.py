from greed_coop_mcts.synth_maps.generate import load_synth_meta
from greed_coop_mcts.rule_obs import seal_ghost_border

meta=load_synth_meta(10071)
walls=set(map(tuple, meta.get('walls') or []))
stations=set(map(tuple, meta.get('stations') or []))
blocked=seal_ghost_border(set(walls))
poses={'Bumblebee': (5, 4), 'Hound': (5, 3), 'Ironhide': (6, 2), 'Jazz': (4, 4), 'Megatron': (6, 3), 'Optimus': (1, 10), 'Prowl': (2, 11), 'Ratchet': (7, 2), 'Sideswipe': (7, 3), 'Smokescreen': (6, 4)}
occ={v:k for k,v in poses.items()}
lead=(6,2); nxt=(6,3)
reserved={lead,nxt}
print('stations near', sorted(c for c in stations if abs(c[0]-6)<=3 and abs(c[1]-3)<=3))
print('walls near', sorted(c for c in walls if abs(c[0]-6)<=3 and abs(c[1]-3)<=3))
for name,cell in poses.items():
    if abs(cell[0]-6)+abs(cell[1]-2)>4: continue
    opts=[]
    for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
        cand=(cell[0]+dx,cell[1]+dy)
        tags=[]
        if cand in blocked: tags.append('BLK')
        if cand in reserved: tags.append('RSV')
        if cand in occ: tags.append('OCC:'+occ[cand])
        if not tags: tags.append('EMPTY')
        opts.append((cand,','.join(tags)))
    print(name, cell, opts)
