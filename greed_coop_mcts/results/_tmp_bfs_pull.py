from collections import deque
from greed_coop_mcts.synth_maps.generate import load_synth_meta
from greed_coop_mcts.rule_obs import seal_ghost_border

meta=load_synth_meta(10071)
blocked=seal_ghost_border(set(map(tuple, meta.get('walls') or [])))
names=['Bumblebee','Hound','Ironhide','Jazz','Megatron','Optimus','Prowl','Ratchet','Sideswipe','Smokescreen']
pose={'Bumblebee': (5, 4), 'Hound': (5, 3), 'Ironhide': (6, 1), 'Jazz': (4, 4), 'Megatron': (6, 2), 'Optimus': (1, 11), 'Prowl': (2, 14), 'Ratchet': (7, 2), 'Sideswipe': (7, 3), 'Smokescreen': (6, 3)}
occ={v:k for k,v in pose.items()}
serial_lead='Ironhide'; lead_cur=(6,1); nxt=(6,2); blocker='Megatron'
virt_occ=dict(occ); reserved_dst={lead_cur}; moved=set(); desired={n:pose[n] for n in names}
for round_i in range(16):
    came_from={}; q=deque()
    for x in range(1,21):
      for y in range(1,21):
        c=(x,y)
        if c in blocked or c==lead_cur or c in reserved_dst: continue
        if virt_occ.get(c) is not None: continue
        came_from[c]=None; q.append(c)
    while q:
        c=q.popleft()
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
            nbr=(c[0]+dx,c[1]+dy)
            if nbr in blocked or nbr==lead_cur or nbr in came_from: continue
            if not (1<=nbr[0]<=20 and 1<=nbr[1]<=20): continue
            holder=virt_occ.get(nbr)
            if holder is None or holder==serial_lead: continue
            came_from[nbr]=c; q.append(nbr)
    pull=[n for n in names if n!=serial_lead and n not in moved and pose[n] in came_from and came_from[pose[n]] is not None]
    pull.sort(key=lambda n: (0 if n==blocker else 1, abs(pose[n][0]-nxt[0])+abs(pose[n][1]-nxt[1]), n))
    prog=False
    for other in pull:
        cur=pose[other]; prev=came_from.get(cur)
        if prev is None or virt_occ.get(prev) is not None or prev in reserved_dst: continue
        desired[other]=prev
        if virt_occ.get(cur)==other: del virt_occ[cur]
        virt_occ[prev]=other; reserved_dst.add(prev); moved.add(other); prog=True
        print('round',round_i,'move',other,cur,'->',prev)
    print('round',round_i,'nxt_free',virt_occ.get(nxt) is None,'blocker_moved',blocker in moved)
    if not prog: break
    if blocker in moved and virt_occ.get(nxt) is None: break
print('DONE moved',sorted(moved),'nxt_holder',virt_occ.get(nxt))
