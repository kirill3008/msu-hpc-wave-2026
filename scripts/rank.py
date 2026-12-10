"""Pin ranks only to online CPUs allowed by the scheduler."""
import json
import os
import sys
from pathlib import Path


def topology():
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        path = Path('/sys/devices/system/cpu/cpu%d/topology' % cpu)
        key = (int((path / 'physical_package_id').read_text()),
               int((path / 'core_id').read_text()))
        cores.setdefault(key, []).append(cpu)
    return [cpus for _, cpus in sorted(cores.items())]


def placement(cores, ranks, threads, rank):
    if len(cores) != 20:
        raise RuntimeError('Expected 20 physical cores, found %d' % len(cores))
    if not 0 <= rank < ranks:
        raise RuntimeError('Invalid local MPI rank %d/%d' % (rank, ranks))
    if ranks == 20 and threads == 8:
        cpus = cores[rank][:threads]
    else:
        available = [core[s] for s in range(max(map(len, cores)))
                     for core in cores if s < len(core)]
        cpus = available[rank * threads:(rank + 1) * threads]
    if len(cpus) != threads:
        raise RuntimeError('Cannot place %d ranks x %d threads: rank %d has %d CPUs; '
                           'online/allowed SMT counts per core: %s' %
                           (ranks, threads, rank, len(cpus), list(map(len, cores))))
    return cpus


def main():
    ranks, threads = map(int, sys.argv[1:3])
    rank = int(os.environ.get('OMPI_COMM_WORLD_LOCAL_RANK', '0'))
    cpus = placement(topology(), ranks, threads, rank)
    os.sched_setaffinity(0, cpus)
    if set(os.sched_getaffinity(0)) != set(cpus):
        raise RuntimeError('CPU affinity differs from requested placement')
    os.environ.update(OMP_NUM_THREADS=str(threads), OMP_DYNAMIC='FALSE',
                      OMP_PROC_BIND='close', OMP_PLACES=','.join('{%d}' % c for c in cpus))
    directory = os.environ.get('WAVE_PROFILE_DIR')
    if directory:
        global_rank = int(os.environ.get('OMPI_COMM_WORLD_RANK', str(rank)))
        (Path(directory) / ('placement-rank-%d.json' % global_rank)).write_text(
            json.dumps(dict(rank=global_rank, local_rank=rank, cpus=cpus, threads=threads)))
    os.execv(sys.argv[3], sys.argv[3:])


if __name__ == '__main__':
    main()
