import json,os,platform,socket,subprocess
from pathlib import Path
info=dict(host=socket.gethostname(),platform=platform.platform(),affinity=sorted(os.sched_getaffinity(0)),
 cpuinfo=Path('/proc/cpuinfo').read_text())
for name,cmd in [('lscpu',['lscpu']),('gpu',['nvidia-smi','-L']),('gpu_topology',['nvidia-smi','topo','-m'])]:
 try:
  p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,universal_newlines=True)
  info[name]=dict(code=p.returncode,text=p.stdout)
 except OSError as e: info[name]=dict(error=str(e))
print(json.dumps(info))
