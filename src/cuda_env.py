"""Compile the small physical GPU environment with the supplied wheel's NVRTC and CUDA driver."""
import ctypes as C
from functools import lru_cache
from pathlib import Path
import sys
import torch

P=C.c_void_p
def check(code):
    if code:raise RuntimeError(f'CUDA/NVRTC result {code}')

@lru_cache(None)
def kernels(device):
    torch.cuda.init()
    so=next(Path(sys.prefix).glob('lib/python*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.*'))
    nv=C.CDLL(str(so));driver=C.CDLL('libcuda.so.1')
    src=Path(__file__).with_name('ledger_kernel.cu').read_bytes()
    handle=P();check(nv.nvrtcCreateProgram(C.byref(handle),src,b'ledger.cu',0,None,None))
    opts=(C.c_char_p*2)(('--gpu-architecture=compute_%d%d' % torch.cuda.get_device_capability(device)).encode(),b'--std=c++14')
    rc=nv.nvrtcCompileProgram(handle,2,opts)
    if rc:
        length=C.c_size_t();nv.nvrtcGetProgramLogSize(handle,C.byref(length));msg=C.create_string_buffer(length.value)
        nv.nvrtcGetProgramLog(handle,msg);raise RuntimeError(msg.value.decode())
    n=C.c_size_t();check(nv.nvrtcGetPTXSize(handle,C.byref(n)));ptx=C.create_string_buffer(n.value)
    check(nv.nvrtcGetPTX(handle,ptx));check(nv.nvrtcDestroyProgram(C.byref(handle)))
    module=P();check(driver.cuModuleLoadData(C.byref(module),ptx))
    fun={}
    for name in ['features','advance']:
        ptr=P();check(driver.cuModuleGetFunction(C.byref(ptr),module,name.encode()));fun[name]=ptr
    return driver,fun
def launch(name,size,stride,*tensors):
    api,fn=kernels(torch.cuda.current_device());args=[C.c_int(size),C.c_int(stride)]+[P(t.data_ptr()) for t in tensors]
    argv=(P*len(args))(*(C.addressof(x) for x in args))
    check(api.cuLaunchKernel(fn[name],(size+127)//128,1,1,128,1,1,0,P(torch.cuda.current_stream().cuda_stream),argv,None))

