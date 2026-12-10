import json,math,os,random,re,signal,subprocess,sys,time,hashlib
from pathlib import Path
from validation import validate
ROOT=Path(__file__).resolve().parents[2]
EXP=ROOT/'experiments/final-20261117'

def matrix(cluster,stage):
 cores=20 if cluster=='polus' else 48
 configs=[]
 def add(backend,p=1,t=1,h=1,method='none',aux=False):
  configs.append(dict(backend=backend,ranks=p,threads=t,nodes=h,exchange=method,auxiliary=aux))
 add('serial')
 for t in sorted(set([1,4,8,16,32,cores,2*cores])):add('omp',t=t)
 for p in sorted(set([1,4,8,16,32,cores,2*cores])):
  add('mpi',p=p,h=1 if p<=cores else 2,method='packed')
 add('hybrid',method='derived')
 for p in [1,2,4,8]:add('hybrid',p=p,t=4,h=1 if p*4<=cores else 2,
                       method='packed' if p>=8 else 'derived')
 layouts=[(2,10,1),(4,10,2)] if cluster=='polus' else [(2,24,1),(4,12,1),(8,6,1),(16,6,2)]
 for p,t,h in layouts:add('hybrid',p,t,h,'packed' if p>=8 else 'derived')
 if cluster=='polus':
  for g in [1,2,4]:add('cuda',p=g,h=1 if g<=2 else 2)
 if stage=='one':configs=[c for c in configs if c['nodes']==1]
 if stage=='two':
  configs=[c for c in configs if c['nodes']==2]
  # Свои базы ускорения для двухузлового выделения: старые времена не подставляются.
  for backend in ['serial','mpi','hybrid','cuda']:
   add(backend,method='packed' if backend=='mpi' else 'derived' if backend=='hybrid' else 'none',aux=True)
 return configs

def main():
 cluster,stage=sys.argv[1:3];out=Path(sys.argv[3]);out.mkdir(exist_ok=False)
 cores=20 if cluster=='polus' else 48
 if cluster=='starling':
  assert os.environ.get('SLURM_JOB_ID')
  hosts=subprocess.check_output(['scontrol','show','hostnames',os.environ['SLURM_JOB_NODELIST']],universal_newlines=True).split()
 else:
  assert os.environ.get('LSB_JOBID')
  words=os.environ['LSB_MCPU_HOSTS'].split();hosts=words[::2]
 assert len(hosts)==(1 if stage=='one' else 2),hosts
 configs=matrix(cluster,stage)
 protocol=dict(cluster=cluster,stage=stage,hosts=hosts,cores_per_node=cores,configs=configs,
               grids=[128,256,512],lengths=[1,math.pi],steps=20,rounds=5,warmups=1,
               seed=20261117,baseline='same backend 1 rank / 1 thread, same allocation and n/L',
               job=os.environ.get('LSB_JOBID',os.environ.get('SLURM_JOB_ID')))
 (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
 (out/'build-provenance.txt').write_text((EXP/'build-provenance.txt').read_text())
 (out/'source-sha256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'solution/src').iterdir() if p.is_file()},indent=2))
 def launch(nodes,p,t):
  rppn=p//nodes;assert p%nodes==0
  if cluster=='starling':
   return ['mpirun','-launcher','fork' if nodes==1 else 'slurm','-bind-to','none',
           '-hosts',','.join(hosts[:nodes]),'-ppn',str(rppn),'-np',str(p)]
  # Let OpenMPI consume the LSF allocation; explicit FQDN:slots conflicted
  # with its two-node allocation mapping. Restrict only auxiliary one-node runs.
  subset=[] if nodes==len(hosts) else ['--host',','.join(h.split('.')[0] for h in hosts[:nodes])]
  return ['mpirun','--mca','pml','ucx']+subset+[
          '--bind-to','none','--map-by','ppr:%d:node'%rppn,'-np',str(p)]
 command=launch(len(hosts),len(hosts),1)+[sys.executable,str(EXP/'node_info.py')]
 info=subprocess.check_output(command,universal_newlines=True,timeout=60)
 (out/'environment.jsonl').write_text(info)
 if cluster=='starling':assert all('6336Y' in json.loads(l)['cpuinfo'] for l in info.splitlines() if l.startswith('{'))
 count=0
 def run(c,n,L,phase,rnd):
  nonlocal count
  p,t,h=c['ranks'],c['threads'],c['nodes'];b=c['backend'];extra=[]
  binary=b
  if b=='cuda' and p>1:
   binary='mpi_cuda' if p==2 else 'gpu_block'
   extra=['--transport','host'] if p==2 else ['--layout','block','--mode','overlap']
   if p==4 and phase=='preflight':extra+=['--verify','1']
  if b in ['mpi','hybrid']:extra+=['--exchange',c['exchange']]
  command=launch(h,p,t)+[sys.executable,str(EXP/'rank.py'),str(p//h),str(t),str(cores),str(EXP/'bin'/binary)]+extra+['--n',str(n),'--steps','20','--lx',str(L),'--ly',str(L),'--lz',str(L)]
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='0,1')
  start=time.monotonic();proc=subprocess.Popen(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True,start_new_session=True)
  try:stdout,stderr=proc.communicate(timeout=180)
  except subprocess.TimeoutExpired:
   os.killpg(proc.pid,signal.SIGKILL);stdout,stderr=proc.communicate()
   (out/'timeout.txt').write_text(str(command)+'\n'+stdout+stderr)
   raise RuntimeError('timeout')
  with (out/'launcher.log').open('a') as f:f.write(json.dumps(dict(config=c,n=n,length=L,phase=phase,round=rnd,command=command))+'\n'+stdout+stderr+'\n')
  assert proc.returncode==0,(command,stderr[-5000:])
  parsed=[json.loads(l) for l in stdout.splitlines() if l.startswith('{')];assert len(parsed)==1,stdout
  row=parsed[0];validate(row)
  if b=='cuda':assert row.get('gpus',1)==p
  else:assert row['ranks']==p and row['threads']==t,row
  if row.get('verified'):assert row['verification_error']<2e-12
  placements=[json.loads(l[10:]) for l in stderr.splitlines() if l.startswith('PLACEMENT ')]
  assert len(placements)==p,stderr
  byrank={r['rank']:r for r in placements};assert set(byrank)==set(range(p))
  for r in range(p):
   assert byrank[r]['host'].split('.')[0]==hosts[r//(p//h)].split('.')[0],(placements,hosts)
   assert len(byrank[r]['cpus'])==t
  for host in hosts[:h]:
   cpus=[cpu for r in placements if r['host'].split('.')[0]==host.split('.')[0] for cpu in r['cpus']]
   assert len(cpus)==len(set(cpus))==(p//h)*t
  if t>1:
   pins={(int(r),int(thread)):int(cpu) for r,thread,cpu in re.findall(r'^PIN (\d+) (\d+) (\d+)$',stderr,re.MULTILINE)}
   expected={(r,j):cpu for r in range(p) for j,cpu in enumerate(byrank[r]['cpus'])}
   assert pins==expected,(pins,expected)
  count+=1;row.update(config=c,cluster=cluster,phase=phase,round=rnd,placements=placements,
                     wall_seconds=time.monotonic()-start,id=count)
  with (out/'runs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  print(count,b,p,t,h,n,L,phase,rnd,row['seconds'],flush=True)
 for c in configs:run(c,19,1,'preflight',-1)
 rng=random.Random(protocol['seed'])
 for n in protocol['grids']:
  for L in protocol['lengths']:
   for rnd in range(6):
    cases=list(configs);rng.shuffle(cases)
    for c in cases:run(c,n,L,'warmup' if rnd==0 else 'measured',rnd)
 (out/'COMPLETE').write_text('All configurations, placement and numerical checks passed.\n')
if __name__=='__main__':main()
