"""Paired analysis of 30 balanced old/new runs, with percentile bootstrap intervals."""
import collections
import json
import random
import statistics
import sys
from pathlib import Path
from validation import validate


def phase(row, name):
    return max(sum(v['end'] - v['start'] for v in prof['host'] if v['name'] == name)
               for prof in row['host_profiles'])


def interval(values):
    ordered = sorted(values)
    return [ordered[int(.025 * len(ordered))], ordered[int(.975 * len(ordered))]]


def analyze(folder):
    rows = [json.loads(s) for s in (folder / 'runs.jsonl').read_text().splitlines()]
    assert (folder / 'COMPLETE').exists() and len(rows) == 68
    protocol = json.loads((folder / 'protocol.json').read_text())
    pairs = collections.defaultdict(dict)
    for r in rows:
        validate(r)
        if r['phase'] == 'measured':
            label = 'old' if r['variant'] == 'baseline' else 'new'
            assert label not in pairs[r['round']]
            pairs[r['round']][label] = r
    assert sorted(pairs) == list(range(1, 31))
    assert all(set(p) == {'old', 'new'} for p in pairs.values())
    metrics = ['seconds', 'program_seconds', 'mpi_finalize', 'mpi_init',
               'setup_total', 'cleanup', 'host_error_reduce']
    output = dict(pairs=30,bootstrap_samples=20000,confidence=.95,metrics={})
    for metric in metrics:
        values = {label: [pairs[i][label][metric] if metric in ['seconds','program_seconds']
                         else phase(pairs[i][label], metric) for i in range(1,31)]
                  for label in ['old','new']}
        differences = [n-o for o,n in zip(values['old'],values['new'])]
        rng = random.Random(20261210)
        means, medians = [], []
        for _ in range(20000):
            sample = rng.choices(differences, k=30)
            means.append(statistics.mean(sample))
            medians.append(statistics.median(sample))
        result = {label: dict(mean=statistics.mean(v),median=statistics.median(v),
                             stdev=statistics.stdev(v),minimum=min(v),maximum=max(v),
                             values=v) for label,v in values.items()}
        result.update(paired_mean_difference=statistics.mean(differences),
                      paired_median_difference=statistics.median(differences),
                      paired_mean_ci95=interval(means),paired_median_ci95=interval(medians),
                      new_slower_pairs=sum(d>0 for d in differences),differences=differences,
                      order_effect={})
        for first in ['old','new']:
            sample = [d for d,order in zip(differences,protocol['orders']) if order[0]==first]
            result['order_effect'][first+'_first'] = dict(n=len(sample),
                mean_difference=statistics.mean(sample),median_difference=statistics.median(sample))
        output['metrics'][metric] = result
    return output


if __name__ == '__main__':
    print(json.dumps(analyze(Path(sys.argv[1])),indent=2))
