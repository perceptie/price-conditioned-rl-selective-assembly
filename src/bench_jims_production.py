"""Batch-one decision replay. Launch each timing configuration in a fresh process."""
import time
START=time.perf_counter_ns()
import argparse,gzip,hashlib,json,os,resource,subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from cell_jims import Cell,GAINS,simulate
from pd_controller_v4 import RES,PDController
from policy_registry import Controller,SEEDS,ledger
import policy_registry

class TracedCell(Cell):
    def tick(self,t):
        self.previous=(self.pd.clock,self.pd.z.copy(),[len(self.busy[r]) for r in RES],[len(self.resources[r]) for r in RES])
        super().tick(t)
def trace(path,count,smoke):
    root=1000000 if smoke else 1030100
    span=20 if smoke else 50
    rng=np.random.default_rng(4105);rows=[]
    tags=('busy8','busy64','overload16','slow','ref11')
    for g,tag in enumerate(tags):
        want=count//5+int(g<count%5);buf=[];n=0
        def capture(shifts,orders,act,priority,prices):
            nonlocal n
            for s,o,a,p,rho in zip(shifts,orders,act,priority,prices):
                n+=1;i=n-1 if n<=want else int(rng.integers(n))
                if i>=want:continue
                data={k:getattr(o,k) for k in ('r','h','n','m','fixed_mean','fixed_variance','fixed_product','sum_fail')}
                data['locked']=list(o.locked)
                row=dict(order=data,seed=s.seed,key=o.key,B=s.B,T=s.T,now=s.now,cv=s.cv,tag=tag,
                         previous=s.previous,queue=[len(s.resources[r]) for r in RES],price=list(rho),action=int(a),priority=float(p))
                if len(buf)<want:buf.append(row)
                else:buf[i]=row
        simulate([TracedCell(root+i,tag) for i in range(g,span,5)],Controller('PD-SP-MASC'),capture)
        if len(buf)!=want:raise RuntimeError('insufficient reachable states')
        rows.extend(buf)
    rng.shuffle(rows)
    with gzip.open(path,'wt') as f:json.dump(rows,f,allow_nan=False)
class Replay:
    def __init__(self,row):
        self.T,self.B,self.cv,self.now=(row[k] for k in ('T','B','cv','now'))
        self.previous=row['previous'];self.queue=dict(zip(RES,map(range,row['queue'])))
        self.expected=np.array(row['price']);self.tag=row['tag']
        self.pd=PDController(GAINS,dict.fromkeys(RES,1),self.T,False)
        self.beforebusy=dict(zip(RES,map(range,self.previous[2])))
        self.beforequeue=dict(zip(RES,map(range,self.previous[3])))
    def price(self):
        self.pd.clock=self.previous[0];self.pd.z=self.previous[1].copy()
        self.pd.advance(self.now,self.beforebusy,self.beforequeue)
        return self.pd.prices(self.queue)
def mem():
    with open('/proc/self/smaps_rollup') as f:
        return {r.split(':')[0]:int(r.split()[1]) for r in f if r.startswith(('Rss:','Pss:'))}
def gpu_process_mib():
    lines=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
    return sum(int(s.split(',')[1]) for s in lines.splitlines() if s.split(',')[0].strip()==str(os.getpid()))
def benchmark(args):
    torch.set_num_threads(1)
    with gzip.open(args.trace,'rt') as f:rows=json.load(f)
    path=Path(args.out);path.mkdir(parents=True,exist_ok=True)
    inp=[([Replay(row)],[SimpleNamespace(**row['order'])]) for row in rows]
    mode='PD' if args.pricing=='pd' else 'Pooled'
    static=None if args.pricing=='pd' else json.loads(Path(args.price_manifest).read_text())[args.engine]['pooled']
    def ctl(device):return Controller(mode+'-SP-'+args.engine,weights=str(args.weights),device=device,
                                       seeds=(1381,) if args.models==1 else SEEDS,static=static)
    engine=ctl(args.device);gpu=args.device=='cuda'
    reset=None
    if args.cold_cache:
        import ctypes
        lib=ctypes.CDLL('./build/sp_tree_v2.so')
        ptr=ctypes.POINTER(ctypes.c_double)
        lib.tree_geometry.argtypes=[ptr,ptr]
        tau=(ctypes.c_double*4)(1,1,1,1);sigma=(ctypes.c_double*4)(.5,.5,.5,.5)
        def reset():lib.tree_geometry(tau,sigma)
    pss_samples=[mem()['Pss']]
    baseline=mem()
    if gpu:torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter_ns();engine.decide(*inp[0]);cold=time.perf_counter_ns()-t;cold_total=time.perf_counter_ns()-int(os.environ.get('JIMS_PROCESS_START_NS',START))
    resident=mem()
    if args.cold_only:
        record=dict(cold_decision_ms=cold/1e6,process_to_first_decision_ms=cold_total/1e6,baseline_kib=baseline,resident_kib=resident,
                    engine=args.engine,device=args.device,models=args.models,pricing=args.pricing,repeat=args.repeat)
        (path/f'cold_{args.engine}_{args.pricing}_{args.device}_{args.models}_{args.repeat}.json').write_text(json.dumps(record,indent=2))
        return
    for i in range(args.warmup):engine.decide(*inp[i%len(inp)])
    # Instrument the same production path for separate breakdown calls.
    totals=[];acts=[];priorities=[];prices=[]
    for i,(shifts,orders) in enumerate(inp):
        if i%512==0:pss_samples.append(mem()['Pss'])
        if reset:reset()
        if gpu:torch.cuda.synchronize()
        start=time.perf_counter_ns();a,p,r=engine.decide(shifts,orders)
        if gpu:torch.cuda.synchronize()
        totals.append(time.perf_counter_ns()-start);acts.append(int(a[0]));priorities.append(float(p[0]));prices.append(r[0])
    end_to_end=np.array(totals)
    footprint=dict(peak_sampled_pss_kib=max(pss_samples+[mem()['Pss']]),pss_sampling_stride=512,baseline_kib=baseline,resident_kib=resident,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   allocated_bytes=torch.cuda.max_memory_allocated() if gpu else 0,reserved_bytes=torch.cuda.max_memory_reserved() if gpu else 0,
                   nvml_process_mib=gpu_process_mib() if gpu else 0)
    reference=ctl('cpu');error=0.;mismatch=0;disagreements=[]
    for i,(shifts,orders) in enumerate(inp):
        a,p,r=reference.decide(shifts,orders)
        mismatch+=int(a[0]!=acts[i]);error=max(error,abs(float(p[0])-priorities[i]))
        if args.pricing=='pd':np.testing.assert_array_equal(prices[i],rows[i]['price'])
        if args.engine=='MASC' and args.pricing=='pd':
            assert acts[i]==rows[i]['action'] and priorities[i]==rows[i]['priority']
        if a[0]!=acts[i] or not np.isclose(priorities[i],p[0],atol=1e-7,rtol=1e-5):
            disagreements.append(dict(trace_index=i,state=rows[i],cpu_action=int(a[0]),backend_action=acts[i],cpu_priority=float(p[0]),backend_priority=priorities[i]))
    if disagreements:
        (path/f'parity_disagreements_{args.repeat}.json').write_text(json.dumps(disagreements,allow_nan=False))
        raise RuntimeError(f'{len(disagreements)} action or priority discrepancies; see state-level evidence')
    assert mismatch==0
    gate=[];inference=[];device_only=[];dispatch=[]
    def metered(fn,store,events=False):
        def wrapped(*a,**k):
            if events:
                first,last=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                first.record()
            tic=time.perf_counter_ns();result=fn(*a,**k)
            if events:
                last.record();last.synchronize();device_only.append(first.elapsed_time(last)*1e6)
            store.append(time.perf_counter_ns()-tic);return result
        return wrapped
    original=policy_registry.ledger
    policy_registry.ledger=metered(original,gate);engine.values=metered(engine.values,inference,gpu)
    try:
        for inputs in inp:
            if reset:reset()
            tic=time.perf_counter_ns();engine.decide(*inputs)
            dispatch.append(time.perf_counter_ns()-tic-gate[-1]-inference[-1])
    finally:policy_registry.ledger=original
    name=f'{args.engine}_{args.pricing}_{args.device}_{args.models}_{args.repeat}'
    np.savez_compressed(path/(name+'.npz'),total_ns=end_to_end,gate_ns=gate,score_ns=inference,dispatch_pd_ns=dispatch,device_ns=device_only,action=np.array(acts,np.int8),priority=np.array(priorities),station_price=np.array(prices))
    summary=dict(engine=args.engine,pricing=args.pricing,device=torch.cuda.get_device_name() if gpu else 'cpu',models=args.models,
                 cold_cache=args.cold_cache,decisions=len(rows),warmup=args.warmup,visible_uuid=os.environ.get("CUDA_VISIBLE_DEVICES") if gpu else None,repeat=args.repeat,trace_sha256=hashlib.sha256(Path(args.trace).read_bytes()).hexdigest(),
                 warm_total_s=float(end_to_end.sum()/1e9),cold_decision_ms=cold/1e6,process_to_first_decision_ms=cold_total/1e6,
                 median_p95_p99_us=(np.quantile(end_to_end,[.5,.95,.99])/1e3).tolist(),max_us=float(end_to_end.max()/1e3),
                 parity_mismatches=mismatch,max_priority_abs_diff=error,footprint=footprint)
    (path/(name+'.json')).write_text(json.dumps(summary,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--trace',type=Path,required=True);parser.add_argument('--collect',type=int)
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--engine',choices=('MASC','LG-PPO'),default='MASC')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu');parser.add_argument('--models',type=int,choices=(1,5),default=1)
    parser.add_argument('--pricing',choices=('pd','static'),default='pd');parser.add_argument('--repeat',type=int,default=0)
    parser.add_argument('--weights',type=Path,default=Path('weights/v4'));parser.add_argument('--out',type=Path,default=Path('results/bench'))
    parser.add_argument('--warmup',type=int,default=1000);parser.add_argument('--cold-only',action='store_true')
    parser.add_argument('--price-manifest',type=Path,default=Path('results/production/selected_prices.json'))
    parser.add_argument('--cold-cache',action='store_true')
    args=parser.parse_args()
    if args.collect:trace(args.trace,args.collect,args.smoke)
    else:benchmark(args)
