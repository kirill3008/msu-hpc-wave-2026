import json,os,random,signal,statistics,subprocess,sys,time
from pathlib import Path
from validation import validate
ROOT=Path(__file__).resolve().parents[1]
OUT=Path(sys.argv[1]).resolve();OUT.mkdir(parents=True,exist_ok=False)
assert os.environ.get('LSB_JOBID')
hosts=os.environ['LSB_MCPU_HOSTS'].split()[::2];assert len(hosts)==2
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



EXP=ROOT/'experiments/cuda-polish/bin'
for binary in ['check','check-reduction']:
 stdout,stderr=execute(prefix(1,0)+['/usr/local/cuda-10.2/bin/cuda-memcheck',
  '--error-exitcode','87',str(EXP/binary)],binary,120)
 assert 'ERROR SUMMARY: 0 errors' in stdout+stderr
variants=['baseline']+['b%dd%d'%(b,d) for b in [32,64] for d in [16,32,64]]
for v in variants+['sm35']:
 for n in [19,65]:
  run('cuda',4,1,n,9,'check',-1,variant=v,verify=True,
      events='prealloc',reduction='host' if v=='baseline' else 'device')
for events in ['dynamic','off']:
 run('cuda',4,1,65,9,'check',-1,variant='b64d32',events=events,
     reduction='device',verify=True)
protocol=dict(rounds=3,warmups=1,grids=[864,1088],steps={'864':15,'1088':7},
 variants=variants,groups=[(864,1),(864,2),(864,4),(1088,2),(1088,4)],
 notes='Identical binary/source variants in randomized paired rounds. '
       'Detailed profiling is retained for report configurations.')
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
rng=random.Random(20261210)
measured=[]
for n,p in protocol['groups']:
 cases=[(v,'dynamic','host') for v in variants]
 cases += [('b64d32','prealloc','host'),('b64d32','off','host'),
           ('b64d32','dynamic','device'),('b64d32','prealloc','device')]
 for rnd in range(4):
  rng.shuffle(cases)
  for v,e,r in cases:
   row=run('cuda',p,1,n,protocol['steps'][str(n)],
           'warmup' if rnd==0 else 'measured',rnd,host=0 if p<4 else None,
           variant=v,events=e,reduction=r)
   if rnd:measured.append(row)
# Select only kernel shape here; independently confirm the combined change.
selected={}
for n,p in protocol['groups']:
 candidates={v:statistics.median(r['seconds'] for r in measured
             if r['n']==n and r['processes']==p and r['variant']==v
             and r['events']=='dynamic' and r['reduction']=='host')
             for v in variants if v!='baseline'}
 selected['%d/%d'%(n,p)]=min(candidates,key=candidates.get)
(OUT/'selected.json').write_text(json.dumps(selected,indent=2))
for n,p in protocol['groups']:
 for rnd in range(4):
  cases=[('baseline','dynamic','host'),(selected['%d/%d'%(n,p)],'prealloc','device')]
  rng.shuffle(cases)
  for v,e,r in cases:
   run('cuda',p,1,n,protocol['steps'][str(n)],
       'confirmation_warmup' if rnd==0 else 'confirmation',rnd,
       host=0 if p<4 else None,variant=v,events=e,reduction=r)
(OUT/'COMPLETE').write_text('All isolated experiments and combined confirmations passed.\n')
