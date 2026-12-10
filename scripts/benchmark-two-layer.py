import json,os,random,signal,statistics,subprocess,sys,time
from pathlib import Path
from validation import validate
ROOT=Path(__file__).resolve().parents[1]
OUT=Path(sys.argv[1]).resolve();OUT.mkdir(parents=True,exist_ok=False)
assert os.environ.get('LSB_JOBID')
hosts=os.environ['LSB_MCPU_HOSTS'].split()[::2];assert len(hosts)==2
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




protocol=dict(rounds=10,warmups=1,steps={864:15,1000:18,1088:7},
 notes='Paired two/three layer runs, balanced AB/BA; single-GPU 1000 only two layers.')
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
for arch in ['sm_35','sm_60']:
 stdout,stderr=execute(prefix(1,0)+['/usr/local/cuda-10.2/bin/cuda-memcheck',
  '--error-exitcode','87',str(ROOT/'experiments/cuda-two-layer/bin'/('check_'+arch))],
  'check-'+arch,120)
 assert 'ERROR SUMMARY: 0 errors' in stdout+stderr
 for p in [1,2,4]:
  for bx in [32,64]:
   for mode in ['blocking','split','overlap']:
    run('cuda',p,1,65,9,'check',0,arch=arch,block_x=bx,
        host=0 if p<4 else None,mode=mode,verify=True)
cases=[(864,1,32,15),(864,2,32,15),(864,4,32,15),
       (1088,2,64,7),(1088,4,64,7),(1000,2,64,18)]
for n,p,bx,steps in cases:
 for layers in [3,2]:
  run('cuda',p,1,n,steps,'warmup',0,block_x=bx,layers=layers,host=0 if p<4 else None)
for bx in [32,64]:
 run('cuda',1,1,1000,18,'warmup',0,block_x=bx,host=0)
rng=random.Random(20261210)
for rnd in range(1,11):
 order=list(cases);rng.shuffle(order)
 for n,p,bx,steps in order:
  for layers in ([3,2] if rnd%2 else [2,3]):
   run('cuda',p,1,n,steps,'measured',rnd,block_x=bx,layers=layers,
       host=0 if p<4 else None)
 for bx in ([32,64] if rnd%2 else [64,32]):
  run('cuda',1,1,1000,18,'measured',rnd,block_x=bx,host=0)
(OUT/'COMPLETE').write_text('140 measured runs, small checks and memcheck passed.\n')
