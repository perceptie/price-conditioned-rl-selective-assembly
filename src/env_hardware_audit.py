import ctypes, datetime, json, os, platform, subprocess, sys
from pathlib import Path
import numpy, scipy, torch
def cmd(*args):
    return subprocess.check_output(args, text=True).strip()
mpfr=ctypes.CDLL('libmpfr.so.6')
mpfr.mpfr_get_version.restype=ctypes.c_char_p
info=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), host=platform.node(), kernel=platform.release(),
          python=sys.version, executable=sys.executable, numpy=numpy.__version__, scipy=scipy.__version__, scipy_path=scipy.__file__,
          torch=str(torch.__version__), cuda_runtime=torch.version.cuda, mpfr=mpfr.mpfr_get_version().decode(),
          compiler=cmd('g++','--version').splitlines()[0], cpu=cmd('lscpu'), affinity=sorted(os.sched_getaffinity(0)),
          memory=cmd('free','-b'), gpu=cmd('nvidia-smi','--query-gpu=index,uuid,pci.bus_id,name,driver_version,compute_cap,memory.total,memory.free,utilization.gpu','--format=csv'),
          device_load=cmd('nvidia-smi','--query-compute-apps=gpu_uuid,used_memory','--format=csv'))
Path('results/verification/env_hardware_audit.json').write_text(json.dumps(info,indent=2)+'\n')
