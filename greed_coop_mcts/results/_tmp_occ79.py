"""Capture one stuck OCC snapshot for 10079 mid-serial."""
import json, os, sys, time
from pathlib import Path
ROOT = Path(r'd:\compitition\MioVerse\final_version')
sys.path.insert(0, str(ROOT))
os.environ['PYTHONHASHSEED']='0'
os.environ['GREED_SKIP_TRAJ']='0'
os.environ['GREED_LIVELOCK_MODE']='full'
os.environ['GREED_FACN_CKPT']=str(ROOT/'greed_coop_mcts'/'checkpoints'/'facn_k_v1.pt')

# Monkeypatch print to capture OCC
import greed_coop_mcts.solve as S
# Run with short timeout - we need OCC. Instead inject debug into a mini harness
# that replicates topology from a forced mid-state is hard.
# Run solve and parse stdout for first serial-OCC after serial mode.
import subprocess
code = r'''
import json,os,sys,time
from pathlib import Path
ROOT=Path(r"d:\compitition\MioVerse\final_version")
sys.path.insert(0,str(ROOT))
os.environ["PYTHONHASHSEED"]="0"
os.environ["GREED_SKIP_TRAJ"]="0"
os.environ["GREED_LIVELOCK_MODE"]="full"
os.environ["GREED_FACN_CKPT"]=str(ROOT/"greed_coop_mcts"/"checkpoints"/"facn_k_v1.pt")
from greed_coop_mcts.synth_maps.generate import load_synth_meta
from greed_coop_mcts.solve import solve
meta=dict(load_synth_meta(10079)); meta["n_tasks"]=100
r=solve(10079,meta=meta,policy="rrsc",use_facn=True,wall_timeout=60.0,max_sim_time=2500,device="cpu")
print("RESULT",json.dumps({k:r.get(k) for k in ["tasks_completed","sim_time","validate_ok","n_collisions","n_illegal_motion"]}))
'''
p=subprocess.run([sys.executable,'-u','-c',code],cwd=str(ROOT),capture_output=True,text=True,env={**os.environ,'PYTHONPATH':str(ROOT)})
out=(p.stdout or '')+(p.stderr or '')
for ln in out.splitlines():
    if 'serial-OCC' in ln or 'serial-drain' in ln or 'serial-dbg' in ln or 'RESULT' in ln or 'serial-mode' in ln:
        print(ln)
