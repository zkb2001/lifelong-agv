import json
from pathlib import Path
from collections import deque
from greed_coop_mcts.synth_maps.generate import load_synth_meta
from greed_coop_mcts.rule_obs import seal_ghost_border

def load_blocked(idx):
    meta=load_synth_meta(idx)
    mj=meta['map_json']
    if isinstance(mj,str):
        mj=json.loads(Path(mj).read_text(encoding='utf-8'))
    walls=set()
    for o in mj.get('extra_obstacles') or []:
        if isinstance(o,dict): walls.add((int(o['x']),int(o['y'])))
        else: walls.add((int(o[0]),int(o[1])))
    stations=set()
    for d in mj.get('dropoffs') or []: stations.add((int(d['x']),int(d['y'])))
    for p in mj.get('pickups') or []: stations.add((int(p['x']),int(p['y'])))
    move_blk=seal_ghost_border(set(walls))
    return move_blk, stations, mj

def neighbors(c, blocked):
    out=[]
    for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
        n=(c[0]+dx,c[1]+dy)
        if n in blocked: continue
        if not (1<=n[0]<=20 and 1<=n[1]<=20): continue
        out.append(n)
    return out

def analyze(idx, pose, lead, lead_cur, nxt, blocker):
    blocked, stations, mj = load_blocked(idx)
    occ={v:k for k,v in pose.items()}
    print('===',idx,'lead',lead,lead_cur,'nxt',nxt,'blk',blocker)
    print('Hangzhou', [d for d in mj['dropoffs'] if d['name']=='Hangzhou'])
    print('Beijing', [d for d in mj['dropoffs'] if d['name']=='Beijing'])
    # pads for hangzhou = neighbors of center not station_blocked
    st_blk=seal_ghost_border(set(blocked)|stations) # wrong - blocked already sealed
    # show local free graph
    for n,c in sorted(pose.items()):
        opts=[]
        for nb in neighbors(c, blocked):
            if nb==lead_cur: tag='LEAD'
            elif nb in occ: tag='OCC:'+occ[nb]
            else: tag='EMPTY'
            opts.append((nb,tag))
        print(f'{n:12} {c} deg={len(opts)} {opts}')

    # Is local component sealed?
    # BFS empty cells reachable without going through lead
    virt_occ=dict(occ); reserved={lead_cur}; moved=set()
    for ri in range(12):
        came={}; q=deque()
        for x in range(1,21):
          for y in range(1,21):
            c=(x,y)
            if c in blocked or c==lead_cur or c in reserved: continue
            if virt_occ.get(c) is not None: continue
            came[c]=None; q.append(c)
        while q:
            c=q.popleft()
            for nbr in neighbors(c, blocked):
                if nbr==lead_cur or nbr in came: continue
                h=virt_occ.get(nbr)
                if h is None or h==lead: continue
                came[nbr]=c; q.append(nbr)
        moves=[]
        for n,c in pose.items():
            if n==lead or n in moved: continue
            prev=came.get(c)
            if prev is None: continue
            if virt_occ.get(prev) is not None or prev in reserved: continue
            moves.append((n,c,prev))
        print('round',ri,'moves',moves,'nxt_free',virt_occ.get(nxt) is None)
        if not moves: break
        for n,c,prev in moves:
            if virt_occ.get(c)==n: del virt_occ[c]
            virt_occ[prev]=n; reserved.add(prev); moved.add(n)
        if blocker in moved and virt_occ.get(nxt) is None: break
    print('final moved',sorted(moved),'nxt_holder',virt_occ.get(nxt))

pose71={'Bumblebee': (5, 4), 'Hound': (5, 3), 'Ironhide': (6, 2), 'Jazz': (4, 4), 'Megatron': (7, 2), 'Optimus': (1, 2), 'Prowl': (3, 1), 'Ratchet': (7, 3), 'Sideswipe': (6, 3), 'Smokescreen': (6, 4)}
analyze(10071, pose71, 'Ironhide', (6,2), (6,3), 'Sideswipe')
print()
pose79={'Bumblebee': (16, 12), 'Hound': (15, 14), 'Ironhide': (15, 12), 'Jazz': (9, 14), 'Megatron': (10, 14), 'Optimus': (11, 16), 'Prowl': (15, 13), 'Ratchet': (10, 15), 'Sideswipe': (11, 13), 'Smokescreen': (15, 15)}
analyze(10079, pose79, 'Hound', (15,14), (15,13), 'Prowl')
