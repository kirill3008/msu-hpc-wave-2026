import os,sys
from pathlib import Path
ranks_per_node,threads=map(int,sys.argv[1:3])
rank=int(os.environ.get('OMPI_COMM_WORLD_LOCAL_RANK','0'))
cores={}
for cpu in sorted(os.sched_getaffinity(0)):
 p=Path('/sys/devices/system/cpu/cpu%d/topology'%cpu)
 key=(int((p/'physical_package_id').read_text()),int((p/'core_id').read_text()))
 cores.setdefault(key,[]).append(cpu)
ordered=[v for _,v in sorted(cores.items())]
assert len(ordered)==20,len(ordered)
if ranks_per_node==20 and threads==8:
 cpus=ordered[rank][:8]
else:
 available=[v[s] for s in range(min(map(len,ordered))) for v in ordered]
 cpus=available[rank*threads:(rank+1)*threads]
assert len(cpus)==threads
os.sched_setaffinity(0,cpus)
os.environ.update(OMP_NUM_THREADS=str(threads),OMP_DYNAMIC='FALSE',OMP_PROC_BIND='close',
                  OMP_PLACES=','.join('{%d}'%c for c in cpus))
os.execv(sys.argv[3],sys.argv[3:])
