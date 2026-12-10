import json,os,random,signal,statistics,subprocess,sys,time
from pathlib import Path
from validation import validate
ROOT=Path(__file__).resolve().parents[1]
OUT=Path(sys.argv[1]).resolve();OUT.mkdir(parents=True,exist_ok=False)
assert os.environ.get('LSB_JOBID')
hosts=os.environ['LSB_MCPU_HOSTS'].split()[::2];assert len(hosts)==1
(OUT/'provenance.txt').write_text(subprocess.check_output(
 ['sha256sum']+[str(p) for p in sorted((ROOT/'src').iterdir())]+
 [str(ROOT/'bin'/name) for name in ['wave_serial','wave_omp','wave_mpi',
 'wave_hybrid','wave_cuda_sm_35','wave_cuda_sm_60']],universal_newlines=True))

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

def prefix(p):
 return ['mpirun','--mca','pml','ucx','--bind-to','none','--map-by','ppr:%d:node'%p,'-np',str(p)]

# Fail before any long solve if the allocation cannot host every required layout.
execute(prefix(1)+['lscpu'], 'cpu-inventory')
for p, t in [(1, 1), (1, 20), (1, 160), (20, 1), (20, 8), (2, 10), (2, 1)]:
 execute(prefix(p)+[sys.executable, str(ROOT/'scripts/rank.py'), str(p), str(t),
                    '/bin/true'], 'placement-%dx%d' % (p, t))

# Preserve the scheduler's device mask. Log only diagnostic environment variables.
diagnostic = "import os,socket,json; print(json.dumps(dict(host=socket.gethostname(), " \
    "environment={k:v for k,v in os.environ.items() if k.startswith(('CUDA_', 'LSB_GPU', " \
    "'NVIDIA_')) or k == 'LD_LIBRARY_PATH'})))"
execute(prefix(1)+[sys.executable, '-c', diagnostic], 'gpu-environment')
execute(prefix(1)+['nvidia-smi','-q'],'gpu-inventory')
execute(prefix(1)+[str(ROOT/'bin/cuda_kernel_test')],'cuda-independent')
stdout,stderr=execute(prefix(1)+['/usr/local/cuda-10.2/bin/cuda-memcheck',
 '--error-exitcode','87',str(ROOT/'bin/cuda_kernel_test')],'cuda-memcheck',120)
assert 'ERROR SUMMARY: 0 errors' in stdout+stderr
counter=0

def run(kind,p,t,n,steps,phase,rnd,length=1,mode='overlap',verify=False,arch='sm_60'):
 global counter
 counter+=1
 folder=OUT/('run-%04d'%counter);folder.mkdir()
 env=dict(os.environ,WAVE_PROFILE_DIR=str(folder))
 binary='wave_cuda_'+arch if kind=='cuda' else 'wave_'+kind
 command=prefix(p)+[sys.executable,str(ROOT/'scripts/rank.py'),str(p),str(t),
                    str(ROOT/'bin'/binary),'--n',str(n),'--steps',str(steps),
                    '--lx',str(length),'--ly',str(length),'--lz',str(length)]
 if kind=='cuda':command+=['--layout','block','--mode',mode,'--block-x','64','--verify','1' if verify else '0']
 if kind in ['mpi','hybrid']:command+=['--exchange','packed']
 start=time.monotonic();stdout,stderr=execute(command,'run-%04d'%counter,300,env)
 records=[json.loads(l) for l in stdout.splitlines() if l.startswith('{')];assert len(records)==1
 row=records[0];validate(row)
 assert row['n']==n and row['steps']==steps
 profiles=[json.loads((folder/('host-rank-%d.json'%r)).read_text()) for r in range(p)]
 gpu=[]
 if kind=='cuda':
  gpu=[json.loads((folder/('gpu-rank-%d.json'%r)).read_text()) for r in range(p)]
  assert row['gpus']==p and row['nodes']==1
  if verify:assert row['verified']==1 and row['verification_error']<2e-12
 for prof in profiles+gpu:
  for intervals in [prof.get('host',[]),prof.get('gpu',[])]:
   assert all(v['end']>=v['start']>=0 for v in intervals)
 total=max(next(v['end']-v['start'] for v in prof['host'] if v['name']=='program_total')
           for prof in profiles)
 row.update(kind=kind,processes=p,threads=t,phase=phase,round=rnd,id=counter,
            mode=mode if kind=='cuda' else '',arch=arch if kind=='cuda' else '',
            launcher_seconds=time.monotonic()-start,program_seconds=total,
            host_profiles=profiles,gpu_profiles=gpu)
 with (OUT/'runs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 print(counter,kind,p,t,n,steps,phase,row['seconds'],flush=True)
 return row

# Small correctness cases include uneven domains and both compiled device targets.
for kind,p,t in [('serial',1,1),('omp',1,4),('mpi',4,1),('hybrid',4,2)]:
 run(kind,p,t,19,9,'check',-1)
for arch in ['sm_35','sm_60']:
 for p in [1,2]:
  for n in [5,19,65]:run('cuda',p,1,n,9,'check',-1,verify=True,arch=arch)

# Required full-node configurations. Each individual solve is limited to five minutes.
configs=[('serial',1,1),('omp',1,20),('omp',1,160),('mpi',20,1),('hybrid',2,10),('hybrid',20,8),
         ('cuda',1,1),('cuda',2,1)]
# Exercise the exact full-node launch configurations before long-grid warmups.
for kind,p,t in configs:
 run(kind,p,t,65,3,'configuration_check',-1,verify=kind=='cuda')
run('cuda',2,1,65,3,'configuration_check',-1,mode='blocking',verify=True)
rng=random.Random(20261209)
protocol=dict(grids=[1000,1264],rounds=3,warmups=1,configs=configs,steps={"1000":18,"1264":7},
 notes='1264 is a two-GPU capacity test with two time layers: 1 GPU is omitted due to memory capacity. '
       'Speedup baseline is separately compiled serial without OpenMP or MPI. '
       'program_seconds includes setup/cleanup/MPI; seconds is solution wall time.')
for n in protocol['grids']:
 steps=protocol['steps'][str(n)]
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
 cases=[c for c in configs if not (n==1264 and c==('cuda',1,1))]
 for rnd in range(4):
  rng.shuffle(cases)
  for kind,p,t in cases:run(kind,p,t,n,steps,'warmup' if rnd==0 else 'measured',rnd)
 # Matched blocking control: demonstrates the end-to-end effect of overlap.
 for rnd in range(4):run('cuda',2,1,n,steps,'overlap_control',rnd,mode='blocking')
(OUT/'COMPLETE').write_text('All numerical checks and required full-node timing rounds passed.\n')
