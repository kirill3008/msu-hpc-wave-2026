#!/usr/bin/env python3
import json
import random
import statistics as st
import sys
from pathlib import Path

folder = Path(sys.argv[1])
rows = [json.loads(line) for line in (folder / 'runs.jsonl').read_text().splitlines()]
measured = [r for r in rows if r['phase'] == 'measured']
groups = sorted({(r['n'], r['gpus'], r['block_x'], r['layers']) for r in measured})
summary = []
for n, gpus, block_x, layers in groups:
    runs = [r for r in measured if (r['n'], r['gpus'], r['block_x'], r['layers']) ==
            (n, gpus, block_x, layers)]
    assert len(runs) == 10
    item = dict(n=n, gpus=gpus, block_x=block_x, layers=layers, samples=len(runs),
                steps=runs[0]['steps'], max_error=max(r['max_error'] for r in runs),
                modal_error=max(r['modal_error'] for r in runs),
                field_bytes_per_gpu=runs[0]['field_bytes_per_gpu'])
    for key in ['seconds', 'program_seconds', 'launcher_seconds']:
        item[key] = st.median(r[key] for r in runs)
    item['min_seconds'] = min(r['seconds'] for r in runs)
    item['max_seconds'] = max(r['seconds'] for r in runs)
    summary.append(item)
comparisons = []
for key in sorted({(r['n'], r['gpus'], r['block_x']) for r in measured if r['layers'] == 3}):
    by_layer = {layer: {r['round']: r for r in measured
                       if (r['n'], r['gpus'], r['block_x']) == key and r['layers'] == layer}
                for layer in [2, 3]}
    item = dict(n=key[0], gpus=key[1], block_x=key[2])
    for metric in ['seconds', 'program_seconds']:
        differences = [by_layer[2][i][metric] - by_layer[3][i][metric]
                       for i in sorted(by_layer[2])]
        rng = random.Random(20261210)
        boots = sorted(st.mean(rng.choices(differences, k=len(differences)))
                       for _ in range(20000))
        item[metric] = dict(paired_mean_difference=st.mean(differences),
                            ci95=[boots[500], boots[19499]],
                            two_layer_faster=sum(x < 0 for x in differences))
    comparisons.append(item)
(folder / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
(folder / 'paired-analysis.json').write_text(json.dumps(comparisons, indent=2) + '\n')
for r in summary:
    print(r['n'], r['gpus'], r['block_x'], r['layers'],
          'solution %.6f total %.6f error %.3e' %
          (r['seconds'], r['program_seconds'], r['max_error']))
