"""Validate a completed full-node series and summarize measured rounds."""
import collections
import json
import statistics
import sys
from pathlib import Path
from validation import validate


def summarize(folder):
    if not (folder / 'COMPLETE').exists():
        raise RuntimeError('Series is incomplete')
    protocol = json.loads((folder / 'protocol.json').read_text())
    rows = [json.loads(line) for line in (folder / 'runs.jsonl').read_text().splitlines()]
    groups = collections.defaultdict(list)
    for row in rows:
        validate(row)
        if row['phase'] == 'measured':
            key = (row['n'], row['kind'], row['processes'], row['threads'])
            groups[key].append(row)
    expected = {(n, kind, p, t) for n in protocol['grids']
                for kind, p, t in protocol['configs']
                if not (n == 1088 and kind == 'cuda' and p == 1)}
    if set(groups) != expected:
        raise RuntimeError('Missing or unexpected measured configurations')
    summaries = []
    for (n, kind, p, t), samples in sorted(groups.items()):
        if sorted(r['round'] for r in samples) != list(range(1, protocol['rounds'] + 1)):
            raise RuntimeError('Missing/duplicate measured rounds')
        baseline = groups[(n, 'serial', 1, 1)]
        seconds = statistics.median(r['seconds'] for r in samples)
        total = statistics.median(r['program_seconds'] for r in samples)
        speedup = statistics.median(r['seconds'] for r in baseline) / seconds
        summaries.append(dict(n=n, kind=kind, processes=p, threads=t,
                              steps=protocol['steps'][str(n)], samples=len(samples),
                              seconds=seconds, program_seconds=total, speedup=speedup,
                              min_seconds=min(r['seconds'] for r in samples),
                              max_seconds=max(r['seconds'] for r in samples),
                              max_error=max(r['max_error'] for r in samples),
                              modal_error=max(r['modal_error'] for r in samples)))
    return dict(records=len(rows), measured_records=sum(map(len, groups.values())),
                protocol=protocol, summary=summaries)


if __name__ == '__main__':
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
