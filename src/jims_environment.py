"""Record library identities and the actual release hardware without changing the shared environment."""
import ctypes,datetime,hashlib,json,os,platform,subprocess,sys
from pathlib import Path
import numpy as np,scipy,torch
from jims_matrix import OUT,ROOT,dump,sha
def query(*cmd):return subprocess.check_output(cmd,text=True).strip()
if __name__=='__main__':
    lib=ctypes.CDLL('libmpfr.so.6');lib.mpfr_get_version.restype=ctypes.c_char_p
    env=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),host=platform.node(),kernel=platform.release(),python=sys.version,executable=sys.executable,torch=str(torch.__version__),cuda_runtime=torch.version.cuda,numpy=np.__version__,scipy=scipy.__version__,mpfr=lib.mpfr_get_version().decode(),compiler=query('g++','--version').splitlines()[0],cpu=query('lscpu'),allowed_cpus=sorted(os.sched_getaffinity(0)),gpu=query('nvidia-smi','--query-gpu=index,name,uuid,pci.bus_id,compute_cap,driver_version,memory.total,memory.free','--format=csv'),memory=query('free','-b'),single_worker_threads={k:os.environ[k] for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},native={p.name:sha(p) for p in (ROOT/'build').glob('*.so')})
    dump(OUT/'env_hardware_audit.json',env)
