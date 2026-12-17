from greed_coop_mcts.synth_maps.generate import load_synth_meta
from greed_coop_mcts.rule_obs import seal_ghost_border

meta=load_synth_meta(10071)
walls=set(map(tuple, meta.get('walls') or []))
blocked=seal_ghost_border(set(walls))
names=['Bumblebee','Hound','Ironhide','Jazz','Megatron','Optimus','Prowl','Ratchet','Sideswipe','Smokescreen']
pose={'Bumblebee': (5, 4), 'Hound': (5, 3), 'Ironhide': (6, 2), 'Jazz': (4, 4), 'Megatron': (6, 3), 'Optimus': (1, 10), 'Prowl': (2, 11), 'Ratchet': (7, 2), 'Sideswipe': (7, 3), 'Smokescreen': (6, 4)}
occ={v:k for k,v in pose.items()}
serial_lead='Ironhide'; lead_cur=(6,2); nxt=(6,3); blocker='Megatron'
corridor={nxt}; radius=4
desired={n:pose[n] for n in names}
virt_occ=dict(occ)
reserved_nxt={lead_cur, nxt}
moved_wave=set()

def manh(a,b): return abs(a[0]-b[0])+abs(a[1]-b[1])

for round_i in range(10):
    cluster=[n for n in names if n!=serial_lead and n not in moved_wave and manh(pose[n], lead_cur)<=radius]
    def empty_steps(agv):
        cell=pose[agv]; out=[]
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
            cand=(cell[0]+dx,cell[1]+dy)
            if cand in blocked or cand==lead_cur or cand in reserved_nxt: continue
            if not (1<=cand[0]<=20 and 1<=cand[1]<=20): continue
            if virt_occ.get(cand) is not None: continue
            out.append(cand)
        return out
    cluster.sort(key=lambda n: (-len(empty_steps(n)), -manh(pose[n], lead_cur), 0 if n==blocker else 1, n))
    progressed=False
    print('round', round_i, 'cluster', [(n, empty_steps(n)) for n in cluster])
    for other in cluster:
        pool=empty_steps(other)
        if not pool: continue
        cur=pose[other]
        pick=max(pool, key=lambda c: (manh(c, lead_cur), 1 if cur==nxt else 0, 1 if cur in corridor else 0, 0 if c==nxt else 1, c))
        desired[other]=pick
        if virt_occ.get(cur)==other: del virt_occ[cur]
        virt_occ[pick]=other
        reserved_nxt.add(pick)
        moved_wave.add(other)
        progressed=True
        print('  move', other, cur, '->', pick)
    if not progressed:
        if radius<12:
            radius=min(12, radius+4); print(' widen', radius); continue
        break
print('final moving', {n:desired[n] for n in names if desired[n]!=pose[n]})
