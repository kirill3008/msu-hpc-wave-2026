#!/usr/bin/env python3
"""Generate a reviewable comparison from a validated completed allocation."""
import json
import statistics
import sys
from pathlib import Path

folder = Path(sys.argv[1])
summary = json.loads((folder / 'summary.json').read_text())
audit = json.loads((folder / 'audit.json').read_text())
assert audit['status'] == 'PASS'
rows = summary['summary']
names = {'serial':'Последовательная','omp':'OpenMP','mpi':'MPI',
         'hybrid':'MPI + OpenMP','cuda':'CUDA'}
order = {'serial':0,'omp':1,'mpi':2,'hybrid':3,'cuda':4}
lines = ['# Полный узел Polus: согласованное сравнение CPU и GPU', '',
 'Один эксклюзивный узел с 20 физическими ядрами POWER8, SMT8 и двумя P100.',
 'GCC 13.4 для CPU, CUDA 10.2 для GPU, Open MPI 4.0.0. FP64, L=1.',
 'CPU и CUDA хранят два временных слоя. Один прогрев и три измерения каждого',
 'варианта; порядок перемешан по раундам. Все версии каждой сетки используют',
 'одинаковые n, K и шаг времени. Все измерения выполнены в одном выделении.', '',
 '`t` — инициализация физического поля, временные шаги, обмены и проверка ошибки.',
 '`tпол` — от main до завершения освобождения ресурсов и MPI_Finalize;',
 'запуск mpirun не входит. S — относительно отдельного serial без MPI/OpenMP.',
 'δ — наибольшая абсолютная ошибка по точкам и шагам, максимум среди повторов.', '']
for n in summary['protocol']['grids']:
    selected = sorted([r for r in rows if r['n']==n],
                      key=lambda r:(order[r['kind']],r['processes']*r['threads'],r['processes']))
    lines += ['## %d³, %d шагов' % (n,summary['protocol']['steps'][str(n)]), '',
              '| Версия | p×t / GPU | t, с | min–max, с | tпол, с | S | δ |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for r in selected:
        config = '%d GPU' % r['processes'] if r['kind']=='cuda' else '%d×%d' % (
            r['processes'],r['threads'])
        lines.append('| %s | %s | %.6f | %.6f–%.6f | %.6f | %.2f | %.3e |' % (
            names[r['kind']],config,r['seconds'],r['min_seconds'],r['max_seconds'],
            r['program_seconds'],r['speedup'],r['max_error']))
    cpus = [r for r in selected if r['kind'] not in ['serial','cuda']]
    best_solution = min(cpus,key=lambda r:r['seconds'])
    best_total = min(cpus,key=lambda r:r['program_seconds'])
    lines += ['', 'Лучшее измеренное время решения CPU: %s %d×%d, %.6f с.' % (
        names[best_solution['kind']],best_solution['processes'],
        best_solution['threads'],best_solution['seconds'])]
    for gpu in [r for r in selected if r['kind']=='cuda']:
        lines.append('%d GPU быстрее лучшего CPU по решению в %.2f раза, '
                     'по полному времени — в %.2f раза.' % (gpu['processes'],
                     best_solution['seconds']/gpu['seconds'],
                     best_total['program_seconds']/gpu['program_seconds']))
    lines.append('')
lines += ['## Проверки и ограничения', '',
    'Проверены записи всех запусков (%d), конфигурации (%d) и измеряемые повторы (%d).' % (
        audit['records'],audit['groups'],audit['measured_records']),
    'Фактические маски CPU прочитаны для каждого процесса каждого запуска:',
    'число потоков совпадает, маски процессов не пересекаются.',
    'Независимые CUDA-проверки полных полей и cuda-memcheck пройдены;',
    'sm_35/sm_60 проверены на малых сетках. Аналитическая и дискретная проверки',
    'пройдены во всех запусках. Разброс отдельных повторов виден в min–max.',
    'Три повтора — описательная сравнительная серия, не точная оценка малых эффектов.',
    '1264³ не помещается на одном P100, поэтому такой строки нет.',
    'OMP160 и hybrid20×8 используют SMT8, а не 160 физических ядер.',
    'Предыдущие серии сохранены отдельно; здесь старые CPU-базы не подставлялись.', '',
    'Сборка: scripts/build-polus.sh, фактически измеренные хеши — provenance.txt.',
    'Запуск: scripts/polus-capacity-full.lsf и benchmark-capacity-full.py.',
    'Проверка/сводка: scripts/audit-capacity-full.py и summarize-capacity-full.py.',
    'В runs.jsonl сохранены полные поэтапные профили каждого ранга.']
(folder / 'README.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
