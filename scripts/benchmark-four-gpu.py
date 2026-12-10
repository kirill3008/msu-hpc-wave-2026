import json,os,random,signal,statistics,subprocess,sys,time
from pathlib import Path
from validation import validate
ROOT=Path(__file__).resolve().parents[1]
OUT=Path(sys.argv[1]).resolve();OUT.mkdir(parents=True,exist_ok=False)
assert os.environ.get('LSB_JOBID')
hosts=os.environ['LSB_MCPU_HOSTS'].split()[::2];assert len(hosts)==2
(OUT/'provenance.txt').write_text((ROOT/'build/provenance.txt').read_text())

def execute(command,name,timeout=300,env=None):
 process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
     universal_newlines=True,start_new_session=True,env=env)
 try:stdout,stderr=process.communicate(timeout=timeout)
 except subprocess.TimeoutExpired:
  os.killpg(process.pid,signal.SIGKILL);stdout,stderr=process.communicate()
  (OUT/(name+'.log')).write_text(stdout+'\n'+stderr);raise
 (OUT/(name+'.log')).write_text(json.dumps(dict(command=command,returncode=process.returncode))+
                              '\n'+stdout+'\nSTDERR\n'+stderr)
 assert process.returncode==0,(name,stderr[-2000:])
 return stdout,stderr

def prefix(p, host=None):
 command=['mpirun','--mca','pml','ucx','--bind-to','none','--map-by','ppr:2:node']
 if host is not None:command+=['--host',hosts[host]+':2']
 return command+['-np',str(p)]

counter=0
def run(kind,p,t,n,steps,phase,rnd,length=1,mode='overlap',verify=False,arch='sm_60',host=None):
 global counter
 counter+=1
 folder=OUT/('run-%04d'%counter);folder.mkdir()
 env=dict(os.environ,WAVE_PROFILE_DIR=str(folder))
 binary='wave_cuda_'+arch if kind=='cuda' else 'wave_'+kind
 command=prefix(p,host)+[sys.executable,str(ROOT/'scripts/rank.py'),'2',str(t),
                    str(ROOT/'bin'/binary),'--n',str(n),'--steps',str(steps),
                    '--lx',str(length),'--ly',str(length),'--lz',str(length)]
 if kind=='cuda':command+=['--layout','block','--mode',mode,'--verify','1' if verify else '0']
 if kind in ['mpi','hybrid']:command+=['--exchange','packed']
 start=time.monotonic();stdout,stderr=execute(command,'run-%04d'%counter,300,env)
 records=[json.loads(l) for l in stdout.splitlines() if l.startswith('{')];assert len(records)==1
 row=records[0];validate(row)
 assert row['n']==n and row['steps']==steps
 profiles=[json.loads((folder/('host-rank-%d.json'%r)).read_text()) for r in range(p)]
 gpu=[]
 if kind=='cuda':
  gpu=[json.loads((folder/('gpu-rank-%d.json'%r)).read_text()) for r in range(p)]
  assert row['gpus']==p and row['nodes']==(2 if p==4 else 1)
  if verify:assert row['verified']==1 and row['verification_error']<2e-12
 for prof in profiles+gpu:
  for intervals in [prof.get('host',[]),prof.get('gpu',[])]:
   assert all(v['end']>=v['start']>=0 for v in intervals)
 total=max(next(v['end']-v['start'] for v in prof['host'] if v['name']=='program_total')
           for prof in profiles)
 row.update(kind=kind,processes=p,threads=t,phase=phase,round=rnd,id=counter,
            host_index=host,mode=mode if kind=='cuda' else '',arch=arch if kind=='cuda' else '',
            launcher_seconds=time.monotonic()-start,program_seconds=total,
            host_profiles=profiles,gpu_profiles=gpu)
 with (OUT/'runs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 print(counter,kind,p,t,n,steps,phase,row['seconds'],flush=True)
 return row


# Device inventories and placement checks use only the scheduler allocation.
execute(prefix(4)+[sys.executable,str(ROOT/'scripts/rank.py'),'2','1','/bin/true'],
        'placement-four')
execute(prefix(4)+['nvidia-smi','-L'],'gpu-inventory')
execute(prefix(4)+[sys.executable,'-c',
 'import os,socket,json; print(json.dumps(dict(host=socket.gethostname(), '
 'rank=os.environ.get("OMPI_COMM_WORLD_RANK"), '
 'visible=os.environ.get("CUDA_VISIBLE_DEVICES"))))'],'gpu-environment')
for arch in ['sm_35','sm_60']:
 for mode in ['overlap','blocking']:
  for n in [5,19,65]:
   run('cuda',4,1,n,9,'check',-1,mode=mode,verify=True,arch=arch)
for host in [0,1]:
 run('cuda',2,1,65,3,'check',-1,verify=True,host=host)
protocol=dict(grids=[864,1088],steps={'864':15,'1088':7},rounds=3,warmups=1,
 configs=[{'gpus':2,'host_index':0,'mode':'overlap'},
          {'gpus':2,'host_index':1,'mode':'overlap'},
          {'gpus':4,'host_index':None,'mode':'overlap'},
          {'gpus':4,'host_index':None,'mode':'blocking'}],
 notes='Two-GPU references are rerun on each allocated node. Same grids and steps '
       'as the completed single-node series. GPU masks are preserved.')
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
rng=random.Random(20261210)
for n in protocol['grids']:
 for rnd in range(4):
  cases=list(protocol['configs']);rng.shuffle(cases)
  for case in cases:
   run('cuda',case['gpus'],1,n,protocol['steps'][str(n)],
       'warmup' if rnd==0 else 'measured',rnd,mode=case['mode'],host=case['host_index'])
(OUT/'COMPLETE').write_text('All four-GPU checks and timing rounds passed.\n')
