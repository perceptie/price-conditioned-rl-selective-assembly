"""Serial process-level J5 runner with concurrent-load evidence and isolated repeats."""
import argparse,csv,datetime,gzip,itertools,json,os,re,subprocess,sys,time
from pathlib import Path
import numpy as np
from jims_matrix import *
from jims_run_matrix import verify_lock
from jims_table_io import save_table
from gpu_devices import inventory
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def cpu_ticks():
    v=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]));return sum(v),v[3]+v[4]
def gpu_activity():
    # NVIDIA driver percent execution utilization per process. Resident idle contexts have zero SM share.
    p=subprocess.run(['nvidia-smi','pmon','-c','1','-s','um'],capture_output=True,text=True,check=True)
    data=[]
    header=next(line.lstrip('#').split() for line in p.stdout.splitlines() if line.startswith('#') and 'pid' in line and 'fb' in line)
    fb=header.index('fb')
    for line in p.stdout.splitlines():
        f=line.split()
        if len(f)>fb and f[0].isdigit() and f[1].isdigit():data.append(dict(device=int(f[0]),pid=int(f[1]),sm=int(f[3]) if f[3].isdigit() else 0,fb_mib=int(f[fb]) if f[fb].isdigit() else 0))
    return data
def watch(device,exclude=0):
    start=cpu_ticks();t=time.monotonic();a=gpu_activity();time.sleep(max(0,1.1-(time.monotonic()-t)));end=cpu_ticks()
    dt=end[0]-start[0];idle=end[1]-start[1];cores=(dt-idle)/dt*len(os.sched_getaffinity(0))
    other=sum(v['sm'] for v in a if device is not None and v['device']==device['index'] and v['pid']!=exclude)
    return dict(utc=stamp(),host_busy_core_equivalents=cores,target_foreign_gpu_sm_percent=other,child_fb_mib=sum(v['fb_mib'] for v in a if v['pid']==exclude),processes=a)
def quiet(data,started=False):
    return all(v['target_foreign_gpu_sm_percent']<=5 and v['host_busy_core_equivalents']<=(5 if started else 4) for v in data)
def campaigns():
    for mode in ('static','pd'):
        yield ('MASC',mode,'cpu',1,False)
        yield ('MASC',mode,'cpu',1,True)
        for backend,n in itertools.product(('cpu','4090','2080Ti'),(1,5)):yield ('LG-PPO',mode,backend,n,False)
def run(conf,repeat,cold):
    e,mode,backend,n,clear=conf
    label='_'.join(map(str,conf));p=OUT/'latency'/label;p.mkdir(exist_ok=True)
    state=p/(('cold' if cold else 'warm')+f'_{repeat}.complete.json')
    if state.exists():return
    gpu=None
    if backend!='cpu':
        cap='8.9' if backend=='4090' else '7.5'
        gpu=max([g for g in inventory() if g['cap']==cap],key=lambda v:v['free_mib'])
        if gpu['free_mib']<1200:raise RuntimeError('Insufficient free GPU memory for isolation')
    pre=[watch(gpu) for _ in range(3)]
    if not quiet(pre):
        dump(OUT/'latency/awaiting_isolation.json',dict(configuration=conf,condition='preflight',samples=pre));raise BlockingIOError('Host or selected GPU has competing activity')
    attempt=p/'attempts'/f'{repeat}_{int(cold)}_{time.time_ns()}';attempt.mkdir(parents=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu['uuid'] if gpu else '',JIMS_PROCESS_START_NS=str(time.perf_counter_ns()))
    tracefile=OUT/'latency'/('first_state.json.gz' if cold else 'trace.json.gz')
    cmd=[sys.executable,'src/bench_jims_production.py','--trace',str(tracefile),'--engine',e,'--pricing',mode,'--device','cuda' if gpu else 'cpu','--models',str(n),'--weights',str(OUT/'weights'),'--out',str(attempt),'--repeat',str(repeat)]
    if cold:cmd+=['--cold-only']
    if clear:cmd+=['--cold-cache']
    tic=time.monotonic();samples=[]
    with (p/f'{repeat}_{cold}.log').open('a') as f:
        proc=subprocess.Popen(cmd,env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        while proc.poll() is None:
            samples.append(watch(gpu,proc.pid));time.sleep(.5)
    audit=dict(configuration=conf,repeat=repeat,cold=cold,preflight=pre,workload=samples,child_exit=proc.returncode,elapsed=time.monotonic()-tic)
    if proc.returncode:dump(attempt/'failed.json',audit);raise RuntimeError(str(cmd))
    # Sustained competing work invalidates a repeat. Preserve the audit, then repeat cleanly.
    bad=any(all(not quiet([x],True) for x in samples[i:i+3]) for i in range(len(samples)-2))
    if bad:dump(attempt/'contended.json',audit);raise BlockingIOError('Contention during timing repeat')
    for artifact in attempt.iterdir():artifact.replace(p/artifact.name)
    dump(state,audit)
def summarize():
    res=[]
    for conf in campaigns():
        e,mode,backend,n,clear=conf;p=OUT/'latency'/'_'.join(map(str,conf));device='cpu' if backend=='cpu' else 'cuda'
        prefix=f'{e}_{mode}_{device}_{n}_'
        warm=[read(p/(prefix+str(r)+'.json')) for r in range(5)]
        assert all(r['parity_mismatches']==0 and r['warmup']==1000 and r['decisions']==10000 for r in warm)
        # Cold-native process launches are already measured for the same official configuration.
        coldp=OUT/'latency'/'_'.join(map(str,(e,mode,backend,n,False)))
        cold=[read(coldp/('cold_'+prefix+str(r)+'.json'))['process_to_first_decision_ms'] for r in range(10)]
        values={k:np.stack([np.load(p/(prefix+str(i)+'.npz'))[k] for i in range(5)]) for k in ('total_ns','gate_ns','score_ns','dispatch_pd_ns','device_ns')}
        x=values['total_ns'];v=np.quantile(x,[.5,.95,.99])/1000
        # Resample processes and contiguous blocks of 100 states, preserving local dependence.
        rng=np.random.default_rng(4106);blocks=x.reshape(5,100,100);samples=[]
        for _ in range(10000):
            pp=rng.integers(5,size=5);b=rng.integers(100,size=(5,100))
            samples.append(np.quantile(blocks[pp[:,None],b],[.5,.95,.99])/1000)
        latency_ci=np.quantile(samples,[.025,.975],axis=0).tolist()
        res.append(dict(engine=e,pricing=mode,backend=backend,models=n,native_cold_cache=clear,repeats=5,timed_decisions=x.size,median_us=v[0],p95_us=v[1],p99_us=v[2],uncertainty_median_p95_p99_us=latency_ci,p99_over_inspection_cycle=v[2]/1200000,gate_median_us=np.median(values['gate_ns'])/1000,model_median_us=np.median(values['score_ns'])/1000,dispatch_median_us=np.median(values['dispatch_pd_ns'])/1000,device_median_us=np.median(values['device_ns'])/1000 if backend!='cpu' else None,cold_launches=len(cold),cold_median_ms=np.median(cold),cold_quartiles_ms=np.quantile(cold,[.25,.75]).tolist(),cold_max_ms=max(cold),peak_rss_kib=max(r['footprint']['peak_rss_kib'] for r in warm),peak_sampled_pss_kib=max(r['footprint']['peak_sampled_pss_kib'] for r in warm),peak_reserved_bytes=max(r['footprint']['reserved_bytes'] for r in warm),nvml_process_mib=max(r['footprint']['nvml_process_mib'] for r in warm),parity_mismatches=0,max_priority_error=max(r['max_priority_abs_diff'] for r in warm)))
        audits=[read(p/f'warm_{r}.complete.json') for r in range(5)]
        res[-1]['nvml_peak_sampled_mib']=max(v['child_fb_mib'] for audit in audits for v in audit['workload'])
        res[-1]['cuda_max_allocated_bytes']=max(r['footprint']['allocated_bytes'] for r in warm)
        res[-1]['median_p95_p99_ms']=(v/1000).tolist()
        res[-1]['inspection_cycle_over_p99']=1200000/v[2]
        res[-1]['measured_over_1200ms']=int((x>=1200000000).sum())
        res[-1]['maximum_us']=float(x.max()/1000)
        res[-1]['per_process_quantiles_us']=(np.quantile(x,[.5,.95,.99],axis=1).T/1000).tolist()
        res[-1]['baseline_rss_pss_kib']=[r['footprint']['baseline_kib'] for r in warm]
        res[-1]['loaded_rss_pss_delta_kib']=[{k:r['footprint']['resident_kib'][k]-r['footprint']['baseline_kib'][k] for k in ('Rss','Pss')} for r in warm]
        res[-1]['network_checkpoint_bytes']=sum((OUT/'weights'/f'full_{s}.pt').stat().st_size for s in (SEEDS[:1] if n==1 else SEEDS)) if e=='LG-PPO' else 0
    save_table(OUT/'tables/latency.csv',res)
if __name__=='__main__':
    verify_lock()
    if not (OUT/'tables/completeness.json').exists():raise RuntimeError('J5 needs completed shared-host production workload')
    with gzip.open(OUT/'latency/trace.json.gz','rt') as f:first=json.load(f)[0]
    with gzip.open(OUT/'latency/first_state.json.gz','wt') as f:json.dump([first],f)
    try:
        for cfg in campaigns():
            if not cfg[-1]:
                for r in range(10):run(cfg,r,True)
            for r in range(5):run(cfg,r,False)
    except BlockingIOError as exc:
        print(str(exc),flush=True);sys.exit(75)
    summarize()
