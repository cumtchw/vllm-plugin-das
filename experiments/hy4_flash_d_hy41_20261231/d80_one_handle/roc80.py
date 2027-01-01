"""Pinned rocBLAS solutions using one reusable handle per device/stream/dtype."""
import os,ctypes as C,torch
from pathlib import Path
from functools import lru_cache
P=C.c_void_p; I=C.c_int
@lru_cache(None)
def lib():
    file=Path(__file__).with_name('roc.so')
    if not file.exists(): file=Path('/workspace/d80/roc.so')
    obj=C.CDLL(str(file))
    obj.d74_create.argtypes=[P,I,I,I,I,I,P,C.c_size_t,P]
    obj.d74_reconfigure.argtypes=[P,I,I,I,I,I,P]
    obj.d74_run.argtypes=[P,P,P,P,I]
    obj.d74_close.argtypes=[P]; obj.d74_close.restype=None
    return obj
@lru_cache(None)
def workspace(dev):
    with torch.inference_mode(False): return torch.empty(64<<20,dtype=torch.uint8,device=dev)
@lru_cache(None)
def handle(dev,stream,fp32):
    p=P(); ws=workspace(dev)
    # shape is replaced before every launch. Use a valid compact initial config.
    err=lib().d74_create(C.byref(p),1,1,1,1,int(fp32),ws.data_ptr(),ws.numel(),stream)
    if err: raise RuntimeError(f'D80 handle create failed {err} stream={stream} dev={dev}')
    return p
def call(x,t,n,k,layout,solution):
    m=x.shape[0]; assert x.is_cuda and x.device==t.device and x.is_contiguous() and t.is_contiguous()
    assert x.dtype==t.dtype and x.dtype in (torch.bfloat16,torch.float32) and x.shape==(m,k)
    assert t.shape==((n,k) if layout=='TN' else (k,n))
    stream=torch.cuda.current_stream(x.device)
    p=handle(x.device,stream.cuda_stream,x.dtype==torch.float32)
    err=lib().d74_reconfigure(p,m,int(layout=='NN'),n,k,int(x.dtype==torch.float32),stream.cuda_stream)
    if err: raise RuntimeError(f'D80 reconfigure failed {err} m={m} layout={layout} n={n} k={k} stream={stream.cuda_stream}')
    y=torch.empty((m,n),device=x.device,dtype=x.dtype)
    status=lib().d74_run(p,t.data_ptr(),x.data_ptr(),y.data_ptr(),solution)
    if status: raise RuntimeError('D80 launch failed '+str(status))
    return y
