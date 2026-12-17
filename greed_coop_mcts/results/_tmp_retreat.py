import json
from pathlib import Path
from collections import deque
from greed_coop_mcts.synth_maps.generate import load_synth_meta
from greed_coop_mcts.rule_obs import seal_ghost_border

meta=load_synth_meta(10071)
mj=json.loads(Path(meta['map_json']).read_text(encoding='utf-8'))
walls=set((int(o['x']),int(o['y'])) if isinstance(o,dict) else (int(o[0]),int(o[1])) for o in mj['extra_obstacles'])
blocked=seal_ghost_border(walls)

def nbrs(c):
    for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
        n=(c[0]+dx,c[1]+dy)
        if n not in blocked and 1<=n[0]<=20 and 1<=n[1]<=20: yield n

# After lead retreats (6,2)->(6,1), simulate hole pull
pose={'Bumblebee': (5, 4), 'Hound': (5, 3), 'Ironhide': (6, 1), 'Jazz': (4, 4), 'Megatron': (7, 2), 'Optimus': (1, 2), 'Prowl': (3, 1), 'Ratchet': (7, 3), 'Sideswipe': (6, 3), 'Smokescreen': (6, 4)}
# hole at (6,2)
lead='Ironhide'; lead_cur=(6,1); nxt=(6,3); blocker='Sideswipe'
occ={v:k for k,v in pose.items()}
virt=dict(occ); reserved={lead_cur}; moved=set()
for ri in range(20):
    came={}; q=deque()
    for x in range(1,21):
      for y in range(1,21):
        c=(x,y)
        if c in blocked or c in reserved or c==lead_cur: continue
        if virt.get(c) is not None: continue
        came[c]=None; q.append(c)
    while q:
        c=q.popleft()
        for n in nbrs(c):
            if n==lead_cur or n in came: continue
            h=virt.get(n)
            if h is None or h==lead: continue
            came[n]=c; q.append(n)
    moves=[]
    for n,c in list(pose.items()):
        if n==lead or n in moved: continue
        # use virt position if moved - actually use original until moved
        prev=came.get(c)
        if prev is None or virt.get(prev) is not None or prev in reserved: continue
        moves.append((n,c,prev))
    print('r',ri,'moves',moves,'hole6_2',virt.get((6,2)),'sideswipe',virt.get((6,3)))
    if not moves: break
    for n,c,prev in moves:
        if virt.get(c)==n: del virt[c]
        virt[prev]=n; reserved.add(prev); moved.add(n); pose[n]=prev  # update for multi... wait we use pose for came lookup - NEED virt pose
print('moved',sorted(moved))
