import json,os,socket,sys
from pathlib import Path
rank=int(os.environ.get('OMPI_COMM_WORLD_RANK',os.environ.get('PMI_RANK','0')))
rppn,threads,expected=map(int,sys.argv[1:4])
cores={}
for cpu in sorted(os.sched_getaffinity(0)):
 p=Path('/sys/devices/system/cpu/cpu%d'%cpu)
 key=(int((p/'topology/physical_package_id').read_text()),int((p/'topology/core_id').read_text()))
 cores.setdefault(key,[]).append(cpu)
assert len(cores)==expected,(rank,expected,cores)
ordered=[v for _,v in sorted(cores.items())]
# Сначала один аппаратный поток каждого ядра, затем дополнительные SMT-контексты.
available=[v[s] for s in range(min(map(len,ordered))) for v in ordered]
local=rank%rppn
cpus=available[local*threads:(local+1)*threads]
assert len(cpus)==threads
os.sched_setaffinity(0,cpus)
assert set(os.sched_getaffinity(0))==set(cpus)
os.environ.update(OMP_NUM_THREADS=str(threads),OMP_DYNAMIC='FALSE',OMP_PROC_BIND='close',
 OMP_PLACES=','.join('{%d}'%c for c in cpus),OMP_DISPLAY_AFFINITY='TRUE',
 OMP_AFFINITY_FORMAT='PIN %d %%n %%A'%rank)
os.environ.pop('OMP_WAIT_POLICY',None);os.environ.pop('GOMP_SPINCOUNT',None)
record=dict(rank=rank,host=socket.gethostname(),cpus=cpus,
 physical_keys=[list(k) for k,v in sorted(cores.items()) if set(v)&set(cpus)])
os.write(2,('PLACEMENT '+json.dumps(record)+'\n').encode())
os.execv(sys.argv[4],sys.argv[4:])
