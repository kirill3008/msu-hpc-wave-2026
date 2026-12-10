import collections, hashlib, json, math, statistics, sys
from pathlib import Path
from validation import validate
from benchmark import matrix
root=Path(__file__).resolve().parents[2]
out=root/'results/final-20261117';out.mkdir(exist_ok=True)
summary=[];total=0;modal=0;manifest={}
for name in sys.argv[1:]:
 folder=Path(name);assert (folder/'COMPLETE').exists(),folder
 protocol=json.loads((folder/'protocol.json').read_text())
 assert protocol['configs']==matrix(protocol['cluster'],protocol['stage'])
 sources=json.loads((folder/'source-sha256.json').read_text())
 for filename,digest in sources.items():
  assert hashlib.sha256((root/'solution/src'/filename).read_bytes()).hexdigest()==digest
 rows=[json.loads(x) for x in (folder/'runs.jsonl').read_text().splitlines()]
 groups=collections.defaultdict(list)
 for r in rows:
  validate(r);total+=1;modal=max(modal,r['modal_error'])
  assert r['steps']==20 and r['lx']==r['ly']==r['lz']
  expected_dt=0.5*r['lx']/(math.sqrt(3)*(r['n']-1))
  assert math.isclose(r['dt'],expected_dt,rel_tol=1e-13)
  c=r['config'];key=(json.dumps(c,sort_keys=True),r['n'],r['lx'])
  groups[key].append(r)
 expected=set()
 for c in protocol['configs']:
  ck=json.dumps(c,sort_keys=True)
  expected.add((ck,19,1))
  assert len(groups[(ck,19,1)])==1
  for n in protocol['grids']:
   for L in protocol['lengths']:
    key=(ck,n,L);expected.add(key);rs=groups[key]
    assert len(rs)==6 and sorted(r['round'] for r in rs)==list(range(6)),key
    measured=[r for r in rs if r['phase']=='measured']
    assert sorted(r['round'] for r in measured)==[1,2,3,4,5]
    assert len([r for r in rs if r['phase']=='warmup' and r['round']==0])==1
    times=[r['seconds'] for r in measured]
    summary.append(dict(c,cluster=protocol['cluster'],stage=protocol['stage'],n=n,length=L,
                        median=statistics.median(times),minimum=min(times),maximum=max(times),
                        error=max(r['max_error'] for r in measured),times=times,allocation=folder.name))
 assert set(groups)==expected
 manifest[folder.name]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file()}
for r in summary:
 base=[x for x in summary if x['allocation']==r['allocation'] and x['backend']==r['backend']
       and x['n']==r['n'] and x['length']==r['length'] and x['ranks']==x['threads']==1]
 assert len(base)==1,r
 r['speedup']=base[0]['median']/r['median'];r['efficiency']=r['speedup']/(r['ranks']*r['threads'])
(out/'summary.json').write_text(json.dumps(summary,indent=2))
(out/'audit.json').write_text(json.dumps(dict(status='PASS',matrix_complete={(r['cluster'],r['stage']) for r in summary}=={('starling','all'),('polus','one'),('polus','two')},runs=total,max_modal_error=modal,manifest=manifest),indent=2))
with (out/'measurements.txt').open('w') as f:
 f.write('cluster backend nodes ranks threads n L median_seconds speedup efficiency max_error min_seconds max_seconds auxiliary\n')
 for r in summary:
  f.write(' '.join(str(r[k]) for k in ['cluster','backend','nodes','ranks','threads','n','length','median','speedup','efficiency','error','minimum','maximum','auxiliary'])+'\n')
print('PASS',total,'runs;',len(summary),'groups; modal error',modal)
