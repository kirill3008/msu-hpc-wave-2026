#!/usr/bin/env python3
"""Локальная проверка корректности; результаты времени не используются как бенчмарк."""
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = shlex.split(os.environ.get('MPIEXEC', 'mpirun'))
records = []


def run(binary, args=(), ranks=1, threads=1, mpi=False, success=True):
    command = [str(ROOT / 'bin' / binary)] + list(args)
    if mpi:
        command = LAUNCHER + ['-np', str(ranks)] + command
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_DYNAMIC='FALSE',
               OMP_WAIT_POLICY='PASSIVE')
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=45)
    assert (result.returncode == 0) == success, (command, result.stdout, result.stderr)
    records.append(dict(command=command, threads=threads, success=success,
                        stdout=result.stdout, stderr=result.stderr))
    return result.stdout


for kind in ['serial', 'omp', 'mpi', 'hybrid']:
    mpi = kind in ['mpi', 'hybrid']
    threaded = kind in ['omp', 'hybrid']
    for ranks in ([1, 3, 8] if mpi else [1]):
        run('check_' + kind, ranks=ranks, threads=2 if threaded else 1, mpi=mpi)
    cases = [(3, 1, (1, 1, 1), None), (19, 2, (1, 1.5, 2), None),
             (20, 21, (math.pi,) * 3, None), (17, 73, (1, 1.5, 2), .002)]
    for n, steps, lengths, dt in cases:
        for method in (['derived', 'packed'] if mpi else ['none']):
            args = ['--n', str(n), '--steps', str(steps)]
            for axis, length in zip('xyz', lengths):
                args += ['--l' + axis, str(length)]
            if dt is not None:
                args += ['--dt', str(dt)]
            if mpi:
                args += ['--exchange', method]
            ranks = (8 if n == 20 else 3) if mpi and n > 3 else 1
            threads = 3 if threaded else 1
            row = json.loads(run('wave_' + kind, args, ranks, threads, mpi))
            assert row['ranks'] == ranks and row['threads'] == threads
            assert row['exchange'] == method
            lam = sum(4 * ((n - 1) / l)**2 * math.sin(math.pi / (2 * (n - 1)))**2
                      for l in lengths)
            theta = 2 * math.asin(row['dt'] * math.sqrt(lam) / 2)
            omega = math.pi * math.sqrt(sum(1 / l**2 for l in lengths))
            peak = math.sin(math.pi * (n // 2) / (n - 1))**3
            expected = [peak * abs(math.cos(s * theta) - math.cos(omega * s * row['dt']))
                        for s in range(steps + 1)]
            assert abs(row['final_error'] - expected[-1]) < 2e-12, row
            assert abs(row['max_error'] - max(expected)) < 2e-12, row
            assert math.isfinite(row['modal_error']) and row['modal_error'] < 2e-12, row
            assert math.isfinite(row['seconds']) and row['seconds'] > 0, row
    for args in [['--n', '2'], ['--dt', '1'], ['--steps', '0'], ['--lx', 'nan'],
                 ['--exchange', 'invalid']]:
        run('wave_' + kind, args, mpi=mpi, success=False)

# При одинаковом конечном времени схема должна показывать второй порядок сходимости.
errors = []
for n, steps in [(17, 20), (33, 40), (65, 80)]:
    row = json.loads(run('wave_serial', ['--n', str(n), '--steps', str(steps)]))
    errors.append(row['final_error'])
ratios = [errors[i] / errors[i + 1] for i in range(2)]
assert all(3.9 < r < 4.1 for r in ratios), ratios
report = dict(status='PASS', runs=len(records), convergence_ratios=ratios, records=records,
              sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted((ROOT/'src').glob('*')) if p.is_file()})
output = ROOT / 'validation.json'
output.write_text(json.dumps(report, indent=2) + '\n')
print('PASS:', len(records), 'correctness runs; full-field and halo checks; convergence', ratios)
