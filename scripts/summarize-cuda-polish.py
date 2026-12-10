import json,collections,statistics,sys
from pathlib import Path
repo=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(repo/'scripts'))
from validation import validate
root=Path(sys.argv[1]);rows=[json.loads(s) for s in (root/'runs.jsonl').read_text().splitlines()]
groups=collections.defaultdict(list)
for r in rows:
 validate(r)
 if r['phase'] in ['measured','confirmation']:
  groups[(r['phase'],r['n'],r['processes'],r['variant'],r['events'],r['reduction'])].append(r)
summary=[]
for (phase,n,p,v,e,red),a in groups.items():
 assert sorted(r['round'] for r in a)==[1,2,3]
 summary.append(dict(phase=phase,n=n,gpus=p,variant=v,events=e,reduction=red,
  seconds=statistics.median(r['seconds'] for r in a),
  min_seconds=min(r['seconds'] for r in a),max_seconds=max(r['seconds'] for r in a),
  program_seconds=statistics.median(r['program_seconds'] for r in a),
  max_error=max(r['max_error'] for r in a),steps=a[0]['steps'],samples=3))
if (root/'COMPLETE').exists():
 assert len(rows)==278 and len(groups)==65
assert all(r['verification_error']<2e-12 for r in rows if r.get('verified'))
print(json.dumps(dict(records=len(rows),summary=summary),indent=2))
