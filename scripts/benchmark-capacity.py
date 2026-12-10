import json,os,random,signal,statistics,subprocess,sys,time
from pathlib import Path
from validation import validate
ROOT=Path(__file__).resolve().parents[1]
OUT=Path(sys.argv[1]).resolve();OUT.mkdir(parents=True,exist_ok=False)
assert os.environ.get('LSB_JOBID')
hosts=os.environ['LSB_MCPU_HOSTS'].split()[::2];assert len(hosts)==1
(OUT/'provenance.txt').write_text((ROOT/'build/two-layer-provenance.txt').read_text())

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
def run(kind,p,t,n,steps,phase,rnd,length=1,mode='overlap',verify=False,arch='sm_60',host=None,block_x=64,layers=2):
 global counter
 counter+=1
 folder=OUT/('run-%04d'%counter);folder.mkdir()
 env=dict(os.environ,WAVE_PROFILE_DIR=str(folder))
 binary=('two_' if layers==2 else 'three_')+arch
 command=prefix(p,host)+[sys.executable,str(ROOT/'scripts/rank.py'),'2',str(t),
                    str(ROOT/'experiments/cuda-two-layer/bin'/binary),'--n',str(n),'--steps',str(steps),
                    '--lx',str(length),'--ly',str(length),'--lz',str(length)]
 if kind=='cuda':command+=['--layout','block','--mode',mode,'--verify','1' if verify else '0','--block-x',str(block_x)]
 if kind in ['mpi','hybrid']:command+=['--exchange','packed']
 start=time.monotonic();stdout,stderr=execute(command,'run-%04d'%counter,300,env)
 records=[json.loads(l) for l in stdout.splitlines() if l.startswith('{')];assert len(records)==1
 row=records[0];validate(row)
 assert row['n']==n and row['steps']==steps
 assert row['block_x']==block_x and row['depth']==64 and row['reduction']=='device'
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
            layers=layers,host_index=host,mode=mode if kind=='cuda' else '',arch=arch if kind=='cuda' else '',
            launcher_seconds=time.monotonic()-start,program_seconds=total,
            host_profiles=profiles,gpu_profiles=gpu)
 with (OUT/'runs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 print(counter,kind,p,t,n,steps,phase,row['seconds'],flush=True)
 return row





import hashlib
(OUT/'binary-sha256.txt').write_text(hashlib.sha256(
 (ROOT/'experiments/cuda-two-layer/bin/two_sm_60').read_bytes()).hexdigest()+'\n')
probes=[]
for n in [1264,1276,1277,1278,1279,1280]:
 folder=OUT/('probe-%d'%n);folder.mkdir()
 env=dict(os.environ,WAVE_PROFILE_DIR=str(folder))
 cmd=prefix(2,0)+[sys.executable,str(ROOT/'scripts/rank.py'),'2','1',
   str(ROOT/'experiments/cuda-two-layer/bin/two_sm_60'),
   '--n',str(n),'--steps','1','--block-x','64','--mode','overlap']
 start=time.monotonic()
 proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
     universal_newlines=True,start_new_session=True,env=env)
 try:stdout,stderr=proc.communicate(timeout=60)
 except subprocess.TimeoutExpired:
  os.killpg(proc.pid,signal.SIGKILL);raise
 (folder/'stdout.txt').write_text(stdout)
 (folder/'stderr.txt').write_text(stderr)
 rows=[json.loads(line) for line in stdout.splitlines() if line.startswith('{')]
 if proc.returncode==0:
  assert len(rows)==1
  row=rows[0];validate(row)
  probes.append(dict(n=n,status='fits',record=row))
 else:
  assert 'out of memory' in stderr.lower(),stderr
  probes.append(dict(n=n,status='out_of_memory',returncode=proc.returncode))
 print('CAPACITY',n,probes[-1]['status'],flush=True)
 (OUT/'capacity.json').write_text(json.dumps(probes,indent=2))
# Confirm actual time integration at the largest fitting grid, not just allocation.
limit=max(p['n'] for p in probes if p['status']=='fits')
run('cuda',2,1,limit,7,'limit_check',0,block_x=64,host=0)
# Preserve 18 steps for the friend's grid; keep 7 for the large capacity grid.
cases=[(1000,1,18),(1000,2,18),(1264,2,7)]
(OUT/'protocol.json').write_text(json.dumps(dict(cases=cases,block_x=64,
 rounds=7,warmups=1,precision='FP64',layers=2,
 notes='Capacity probes are not timing samples. GPU-only series; CPU bases require matching K.'),indent=2))
for n,p,steps in cases:run('cuda',p,1,n,steps,'warmup',0,block_x=64,host=0)
rng=random.Random(20261210)
for rnd in range(1,8):
 order=list(cases);rng.shuffle(order)
 for n,p,steps in order:run('cuda',p,1,n,steps,'measured',rnd,block_x=64,host=0)
(OUT/'COMPLETE').write_text('Capacity probes, maximum-grid integration and 21 measured runs passed.\n')
