import csv,json,statistics as st,sys
from collections import defaultdict
from pathlib import Path
from validation import validate
root=Path(sys.argv[1]);assert (root/'COMPLETE').exists()
rows=[json.loads(line) for line in (root/'runs.jsonl').read_text().splitlines()]
assert len(rows)==392,len(rows)
groups=defaultdict(dict)
for r in rows:
    validate(r)
    if r['phase']=='measured':
        c=r['config'];key=(r['n'],r['lx'],c['backend'],c['ranks'],c['threads'],c['nodes'])
        assert r['round'] not in groups[key];groups[key][r['round']]=r
assert len(groups)==48
summary=[]
for key,rounds in sorted(groups.items()):
    assert set(rounds)==set(range(1,8))
    n,L,b,p,t,nodes=key;times=[r['seconds'] for r in rounds.values()]
    baseline=groups[(n,L,b,1,1,1)]
    one_node=groups[(n,L,b,48 if b=='mpi' else 8,1 if b=='mpi' else 6,1)]
    seconds=st.median(times);speed=st.median(r['seconds'] for r in baseline.values())/seconds
    scale=st.median(r['seconds'] for r in one_node.values())/seconds
    summary.append(dict(n=n,length=L,backend=b,ranks=p,threads=t,nodes=nodes,
                        median=seconds,minimum=min(times),maximum=max(times),
                        speedup=speed,efficiency=speed/(p*t),
                        scaling_vs_48=scale,node_efficiency=scale/nodes,
                        paired_scaling_vs_48=st.median(one_node[i]['seconds']/rounds[i]['seconds'] for i in rounds),
                        max_error=max(r['max_error'] for r in rounds.values())))
with (root/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
lines=['Starling: 1/2/4 узла, 48/96/192 физических ядра, FP64, 20 шагов.',
       'Медианы 7 повторов; S — относительно своей однопоточной базы,',
       'R — относительно своего варианта на 48 ядрах, Enode=R/число узлов.', '']
for r in summary:
    if r['ranks']==1:continue
    lines.append('{n} L={length:.6g} {backend:6s} {ranks}x{threads} nodes={nodes} '
                 't={median:.6f}s S={speedup:.2f} R={scaling_vs_48:.3f} '
                 'Enode={node_efficiency:.3f}'.format(**r))
(root/'summary.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
