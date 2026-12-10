import json,os,random,signal,statistics,subprocess,sys,time
from pathlib import Path
from validation import validate
ROOT=Path(__file__).resolve().parents[1]
OUT=Path(sys.argv[1]).resolve();OUT.mkdir(parents=True,exist_ok=False)
assert os.environ.get('LSB_JOBID')
hosts=os.environ['LSB_MCPU_HOSTS'].split()[::2];assert len(hosts)==1
(OUT/'provenance.txt').write_text((ROOT/'build/polish-provenance.txt').read_text())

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
 if host is not None:command+=['--host','+n%d' % host]
 return command+['-np',str(p)]

counter=0
def run(kind,p,t,n,steps,phase,rnd,length=1,mode='overlap',verify=False,arch='sm_60',host=None,variant='baseline',events='dynamic',reduction='host'):
 global counter
 counter+=1
 folder=OUT/('run-%04d'%counter);folder.mkdir()
 env=dict(os.environ,WAVE_PROFILE_DIR=str(folder),WAVE_GPU_EVENTS=events)
 binary=ROOT/'experiments/cuda-polish/bin'/variant
 command=prefix(p,host)+[sys.executable,str(ROOT/'scripts/rank.py'),'2',str(t),
                    str(binary),'--n',str(n),'--steps',str(steps),
                    '--lx',str(length),'--ly',str(length),'--lz',str(length)]
 if kind=='cuda':command+=['--layout','block','--mode',mode,'--verify','1' if verify else '0']
 if variant!='baseline':command+=['--reduce',reduction]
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
            variant=variant,events=events,reduction=reduction,host_index=host,mode=mode if kind=='cuda' else '',arch=arch if kind=='cuda' else '',
            launcher_seconds=time.monotonic()-start,program_seconds=total,
            host_profiles=profiles,gpu_profiles=gpu)
 with (OUT/'runs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 print(counter,kind,p,t,n,steps,phase,row['seconds'],flush=True)
 return row




# Use the exact binaries from the original experiment; source edits do not affect them.
import hashlib
expected={line.split()[1]:line.split()[0]
          for line in (ROOT/'build/polish-provenance.txt').read_text().splitlines()
          if len(line.split())==2}
for variant in ['baseline','b64d64']:
 relative='experiments/cuda-polish/bin/'+variant
 assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==expected[relative]
execute(prefix(1,0)+['hostname'],'host')
execute(prefix(1,0)+['nvidia-smi','-q'],'gpu-inventory')
cases={'old':('baseline','dynamic','host'),'new':('b64d64','prealloc','device')}
for label,(v,e,r) in cases.items():
 run('cuda',2,1,65,9,'check',-1,variant=v,events=e,reduction=r,host=0,verify=True)
for rnd in range(3):
 for label in ['old','new'] if rnd%2==0 else ['new','old']:
  v,e,r=cases[label]
  run('cuda',2,1,1088,7,'warmup',rnd,variant=v,events=e,reduction=r,host=0)
# Exactly balanced AB/BA pairs; randomize their order before any measurements.
orders=[['old','new'] for _ in range(15)]+[['new','old'] for _ in range(15)]
rng=random.Random(20261210);rng.shuffle(orders)
(OUT/'protocol.json').write_text(json.dumps(dict(n=1088,steps=7,gpus=2,
 pairs=30,warmup_pairs=3,orders=orders,cases=cases,
 notes='Paired and balanced AB/BA order, exact original binaries, one exclusive node.'),indent=2))
for rnd,order in enumerate(orders,1):
 for label in order:
  v,e,r=cases[label]
  run('cuda',2,1,1088,7,'measured',rnd,variant=v,events=e,reduction=r,host=0)
(OUT/'COMPLETE').write_text('30 balanced measured pairs and numerical checks completed.\n')
