"""J1 production fits, isolated processes per seed and atomic publication."""
import argparse, concurrent.futures as futures, datetime, hashlib, json, os, subprocess, sys, time
from pathlib import Path
from gpu_devices import inventory
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/production'
SEEDS=(1381,2731,4621,6481,8017)
RECIPES=('full','no_switch','old_sampler','no_anchor','no_curriculum','price_blind','lg','a2c')
def timestamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic(path,obj):
    tmp=path.with_suffix('.writing');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path)
def run_fit(job,gpu):
    kind,seed=job
    warm=OUT/'warm';weights=OUT/'weights'
    token=f'{kind}_{seed}'
    logdir=OUT/'training_logs';logdir.mkdir(exist_ok=True)
    dest=warm if kind=='warm' else weights
    dest.mkdir(exist_ok=True)
    record=logdir/(token+'.json')
    if record.is_file():
        meta=json.loads(record.read_text())
        if hashlib.sha256((dest/meta['checkpoint']).read_bytes()).hexdigest()!=meta['sha256']:raise RuntimeError(token)
        return
    tmp=OUT/'training_work'/token;tmp.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='' if gpu is None else gpu['uuid'],PYTHONUNBUFFERED='1')
    runner=[sys.executable,'-c','import runpy,sys,torch;torch.use_deterministic_algorithms(True);p=sys.argv.pop(1);sys.argv[0]=p;runpy.run_path(p,run_name="__main__")']
    args=['--seed',str(seed),'--out',str(tmp)]
    if kind=='warm':
        cmd=runner+['src/stage1_cell.py']+args;stem=f'cell_full_{seed}'
    elif kind=='lag':
        cmd=runner+['src/train_cell_ppo_lag.py']+args+['--warm-dir',str(warm),'--target-decisions','8294400','--shifts-per-update','200','--workers','24'];stem=f'lag_{seed}'
    else:
        cmd=runner+['src/train_price_production.py']+args+['--warm-dir',str(warm),'--recipe',kind,'--updates','1800'];stem=token
    start=time.monotonic();utc=timestamp()
    print(utc,'start',token,gpu and gpu['index'],flush=True)
    with (logdir/(token+'.log')).open('a') as f:subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    info=json.loads((tmp/(f'collector_{seed}.json' if kind=='lag' else stem+'.json')).read_text())
    assert (info['optimized_decisions']==8294400 if kind=='lag' else info['transitions']==(320*1024*8 if kind=='warm' else 8294400))
    checkpoint=tmp/(stem+'.pt');sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    for path in tmp.iterdir():path.replace(dest/path.name)
    atomic(record,dict(seed=seed,recipe=kind,start_utc=utc,finish_utc=timestamp(),seconds=time.monotonic()-start,gpu=gpu,checkpoint=checkpoint.name,sha256=sha))
    print(timestamp(),'done',token,flush=True)
def run(gpu_only=False):
    OUT.mkdir(exist_ok=True);(OUT/'training_logs').mkdir(exist_ok=True)
    gpu=inventory();main=max((g for g in gpu if g['cap']=='8.9'),key=lambda g:g['free_mib'])
    other=max((g for g in gpu if g['cap']=='7.5'),key=lambda g:g['free_mib'])
    slots=[main]*min(6,max(0,(main['free_mib']-1600)//1150))+[other]*min(2,max(0,(other['free_mib']-1600)//1150))
    if not slots:raise RuntimeError('No GPU training headroom')
    with futures.ThreadPoolExecutor(max_workers=len(slots)+3) as pool:
        def batch(jobs):
            pending={};jobs=iter(jobs);available=slots.copy()
            while True:
                while available:
                    job=next(jobs,None)
                    if job is None:break
                    device=available.pop(0)
                    pending[pool.submit(run_fit,job,device)]=device
                if not pending:return
                done,_=futures.wait(pending,return_when=futures.FIRST_COMPLETED)
                for f in done:available.append(pending.pop(f));f.result()
        batch([('warm',s) for s in SEEDS])
        def cpu_seeds():
            with futures.ThreadPoolExecutor(max_workers=3) as cpu:
                list(cpu.map(lambda s:run_fit(('lag',s),None),SEEDS))
        lag=None if gpu_only else pool.submit(cpu_seeds)
        batch([(r,s) for r in RECIPES for s in SEEDS])
        if lag:lag.result()
    if not gpu_only:atomic(OUT/'j1_training_complete.json',dict(utc=timestamp(),warm=5,price_or_baseline=40,full_cell=5))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu-only',action='store_true')
    run(parser.parse_args().gpu_only)
