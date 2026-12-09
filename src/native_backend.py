"""ctypes binding to the C++17/OpenMP Gaussian observation operator."""
import ctypes
import os
from pathlib import Path
import numpy as np

class Native:
    def __init__(self,matrices):
        lib=ctypes.CDLL(str(Path(__file__).resolve().parents[1]/"build/bellman_kernel.so"))
        self.call=lib.observe_rows
        self.call.restype=None
        arr=lambda dtype:np.ctypeslib.ndpointer(dtype=dtype,flags=("C_CONTIGUOUS","ALIGNED"))
        self.call.argtypes=[arr(np.float64),arr(np.float64),arr(np.int32),arr(np.int32),
                            arr(np.float64),ctypes.c_size_t,ctypes.c_int,ctypes.c_int]
        self.threads=int(os.environ.get("SIIC_DP_THREADS",1))
        if not 1<=self.threads<=len(os.sched_getaffinity(0)):raise ValueError("invalid OpenMP thread count")
        self.kernels=[]
        for m in matrices:
            p=np.ascontiguousarray(m.T)
            support=p!=0
            self.kernels.append((p,support.argmax(1).astype(np.int32),(len(p)-1-support[:,::-1].argmax(1)).astype(np.int32)))

    def observe(self,values,n):
        values=np.ascontiguousarray(values,dtype=np.float64)
        out=np.empty_like(values)
        p,first,last=self.kernels[n]
        self.call(values,p,first,last,out,values.size//len(p),len(p),self.threads)
        return out
