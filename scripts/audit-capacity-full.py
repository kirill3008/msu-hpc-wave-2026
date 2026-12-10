#!/usr/bin/env python3
"""Check timing, numerical results, GPU memory and actual CPU placements."""
import importlib.util
import json
import sys
from pathlib import Path

folder = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location('summary',
    Path(__file__).with_name('summarize-capacity-full.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
summary = module.summarize(folder)
rows = [json.loads(line) for line in (folder / 'runs.jsonl').read_text().splitlines()]
placements = []
for row in rows:
    rank_folder = folder / ('run-%04d' % row['id'])
    seen = set()
    for rank in range(row['processes']):
        data = json.loads((rank_folder / ('placement-rank-%d.json' % rank)).read_text())
        cpus = set(data['cpus'])
        assert len(cpus) == row['threads']
        assert data['rank'] == rank
        assert not cpus.intersection(seen), (row['id'], rank)
        seen.update(cpus)
    placements.append(dict(id=row['id'],kind=row['kind'],n=row['n'],
        processes=row['processes'],threads=row['threads'],cpu_count=len(seen)))
    if row['kind'] == 'cuda':
        assert row['depth'] == 64 and row['block_x'] == 64
        assert row['reduction'] == 'device' and row['transport'] == 'host'
        assert row['dims'] == [row['processes'], 1, 1]
        nx = (row['n'] - 2 + row['processes'] - 1) // row['processes']
        assert row['field_bytes_per_gpu'] == 16 * (nx + 2) * row['n'] ** 2
        assert row['field_bytes_per_gpu'] < row['device_free_before']
        if row['phase'] in ['check','configuration_check']:
            assert row['verified'] == 1
    assert row['program_seconds'] > 0 and row['launcher_seconds'] > 0
    for profile in row['host_profiles']:
        names = {event['name'] for event in profile['host']}
        assert 'program_total' in names
        if row['kind'] in ['mpi','hybrid','cuda']:
            assert 'mpi_init' in names and 'mpi_finalize' in names
result = dict(status='PASS',records=len(rows),groups=len(summary['summary']),
              measured_records=summary['measured_records'],
              max_modal_error=max(r['modal_error'] for r in rows),
              placements_checked=len(placements),
              full_node_layouts=sorted({(r['kind'],r['processes'],r['threads'])
                  for r in rows if r['phase']=='measured'}))
(folder / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
(folder / 'placements.json').write_text(json.dumps(placements, indent=2) + '\n')
(folder / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(result, indent=2))
