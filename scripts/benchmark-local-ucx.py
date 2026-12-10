import json,os,random,signal,statistics,subprocess,sys,time
from pathlib import Path
from validation import validate
ROOT=Path(__file__).resolve().parents[1]
OUT=Path(sys.argv[1]).resolve();OUT.mkdir(parents=True,exist_ok=False)
assert os.environ.get('LSB_JOBID')
hosts=os.environ['LSB_MCPU_HOSTS'].split()[::2];assert len(hosts)==2
(OUT/'provenance.txt').write_text((ROOT/'build/device-provenance.txt').read_text())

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

def prefix(p, host=None, engine='system'):
 command=['mpirun','--mca','pml','ucx','--bind-to','none','--map-by','ppr:2:node']
 if host is not None:command+=['--host','+n%d' % host]
 return command+['-np',str(p)]

counter=0
def run(kind,p,t,n,steps,phase,rnd,length=1,mode='overlap',verify=False,arch='sm_60',host=None,engine='system',transport='host',diagnostic=False):
 global counter
 counter+=1
 folder=OUT/('run-%04d'%counter);folder.mkdir()
 env=dict(os.environ,WAVE_PROFILE_DIR=str(folder))
 if engine=='local':
  env['LD_LIBRARY_PATH']=str(ROOT/'toolchains/ucx-1.14.1/lib')+':'+env.get('LD_LIBRARY_PATH','')
  env['UCX_MEMTYPE_CACHE']='n'
  if diagnostic:env['UCX_LOG_LEVEL']='info'
  if diagnostic:env['UCX_PROTO_INFO']='y'
 binary='wave_cuda_device_test'
 command=prefix(p,host,engine)+[sys.executable,str(ROOT/'scripts/rank.py'),'2',str(t),
                    str(ROOT/'bin'/binary),'--n',str(n),'--steps',str(steps),
                    '--lx',str(length),'--ly',str(length),'--lz',str(length)]
 if kind=='cuda':command+=['--layout','block','--mode',mode,'--verify','1' if verify else '0','--transport',transport]
 if kind in ['mpi','hybrid']:command+=['--exchange','packed']
 start=time.monotonic();stdout,stderr=execute(command,'run-%04d'%counter,60 if phase=='check' else 180,env)
 records=[json.loads(l) for l in stdout.splitlines() if l.startswith('{')];assert len(records)==1
 row=records[0];validate(row)
 assert row['n']==n and row['steps']==steps and row['transport']==transport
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
            engine=engine,host_index=host,mode=mode if kind=='cuda' else '',arch=arch if kind=='cuda' else '',
            launcher_seconds=time.monotonic()-start,program_seconds=total,
            host_profiles=profiles,gpu_profiles=gpu)
 with (OUT/'runs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 print(counter,kind,p,t,n,steps,phase,row['seconds'],flush=True)
 return row



local_env=dict(os.environ)
local_env['LD_LIBRARY_PATH']=str(ROOT/'toolchains/ucx-1.14.1/lib')+':'+local_env.get('LD_LIBRARY_PATH','')
execute(prefix(4)+[str(ROOT/'toolchains/ucx-1.14.1/bin/ucx_info'),'-d'],
        'local-ucx-devices',env=local_env)
execute(prefix(4)+['/bin/sh','-c',
 'hostname; grep -E "nv_peer_mem|nvidia_peermem" /proc/modules; nvidia-smi topo -m'],
 'capabilities')
execute(['ldd','/polusfs/soft/ompi4.0.0/lib/openmpi/mca_pml_ucx.so'],
        'local-ucx-linkage',env=local_env)
passed=[];failures=[]
for p in [2,4]:
 for engine,transport in [('system','host'),('local','host'),('local','device')]:
  case=dict(p=p,engine=engine,transport=transport,host=0 if p==2 else None)
  try:
   for n in [19,65,256]:
    run('cuda',p,1,n,9,'check',-1,verify=True,engine=engine,transport=transport,
        host=case['host'],diagnostic=engine=='local' and transport=='device')
  except (AssertionError,subprocess.TimeoutExpired) as error:
   failures.append(dict(case=case,error=str(error)[-2000:]))
   (OUT/'failures.json').write_text(json.dumps(failures,indent=2))
  else:passed.append(case)
assert any(c['engine']=='system' and c['transport']=='host' for c in passed)
protocol=dict(grids=[864,1088],steps={'864':15,'1088':7},rounds=3,warmups=1,
              passed=passed,failures=failures,
              notes='System UCX 1.3 host versus local UCX 1.14.1 host/device. '
                    'Local CUDA builds use UCX_MEMTYPE_CACHE=n for static CUDA runtime.')
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
rng=random.Random(20261210)
for n in protocol['grids']:
 for rnd in range(4):
  cases=list(passed);rng.shuffle(cases)
  for c in cases:
   run('cuda',c['p'],1,n,protocol['steps'][str(n)],
       'warmup' if rnd==0 else 'measured',rnd,engine=c['engine'],
       transport=c['transport'],host=c['host'])
(OUT/'COMPLETE').write_text('Capability probes and supported transport measurements completed.\n')
