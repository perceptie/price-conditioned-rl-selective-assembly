"""Run the locked J5 decision benchmark serially, with the authorized shared-host audit."""
import csv
import datetime
import fcntl
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from jims_matrix import OUT, ROOT, dump, read, sha
from jims_latency import campaigns, gpu_activity, summarize
from jims_run_matrix import verify_lock

LAT = OUT / "latency"
GPU_INDEX = {"2080Ti": (0, "2080 Ti"), "4090": (1, "4090")}
FIELDS = "index,uuid,name,utilization.gpu,memory.used,memory.free,memory.total"
RULE = "shared Linux workstation, single benchmark process at a time"

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def ticks():
    rows = {}
    with open("/proc/stat") as stream:
        for line in stream:
            f = line.split()
            if not f[0].startswith("cpu"):
                break
            v = [int(x) for x in f[1:9]]
            rows[f[0]] = (sum(v), v[3], v[4])
    return rows

def other_jobs(exclude):
    found = []
    for proc in Path("/proc").glob("[0-9]*"):
        pid = int(proc.name)
        if pid in exclude:
            continue
        try:
            command = (proc / "cmdline").read_bytes().split(b"\0")
            if not command or not command[0]:
                continue
            executable = Path(os.fsdecode(command[0])).name
            if executable in {"sh", "bash", "zsh", "ssh", "grep", "ps", "sleep", "rsync", "nvidia-smi", "cat", "tail", "head", "find", "wc"}:
                continue
            cwd = (proc / "cwd").resolve(strict=True)
            in_project = cwd == ROOT or ROOT in cwd.parents or any(os.fsencode(ROOT) + b"/src/" in part for part in command[1:])
            if in_project and (("python" in executable and command[1:2] != [b"-"]) or executable in {"gcc","g++","cc1plus","make","cmake"} or (ROOT / "build") in (proc / "exe").resolve().parents):
                found.append({"pid":pid,"program":executable})
        except (OSError, RuntimeError, IndexError):
            continue
    return found

def snapshot(child=0):
    start = ticks()
    begin = time.monotonic()
    query = subprocess.check_output(["nvidia-smi","--query-gpu="+FIELDS,"--format=csv,noheader,nounits"],text=True)
    devices = {}
    for i,uid,name,util,used,free,total in csv.reader(query.splitlines(),skipinitialspace=True):
        devices[int(i)] = {"index":int(i),"uuid":uid,"name":name,"sm_percent":int(util),
                           "vram_used_mib":int(used),"vram_free_mib":int(free),"vram_total_mib":int(total)}
    time.sleep(max(0,0.35-(time.monotonic()-begin)))
    end = ticks()
    idle = {}
    for k,(total,raw_idle,io) in end.items():
        t,idle0,io0=start[k]
        if total!=t:
            idle[k] = 100*(raw_idle-idle0)/(total-t)
    a,b,c=os.getloadavg()
    jobs=other_jobs({os.getpid(),child})
    return {"utc":now(),"sample_seconds":time.monotonic()-begin,"load_1_5_15":[a,b,c],
            "cpu_idle_percent":idle["cpu"],"cpu_ticks_start":start["cpu"],"cpu_ticks_end":end["cpu"],
            "per_cpu_idle_percent":{k:v for k,v in idle.items() if k!="cpu"},"gpus":devices,"other_study_jobs":jobs}

def select_cpu(before):
    idle=before["per_cpu_idle_percent"]
    def available(core):
        siblings=Path(f"/sys/devices/system/cpu/cpu{core}/topology/thread_siblings_list").read_text().strip()
        group=[]
        for item in siblings.split(","):
            bounds=[int(x) for x in item.split("-")]
            group.extend(range(bounds[0],bounds[-1]+1))
        return (min(idle.get(f"cpu{v}",0) for v in group),idle.get(f"cpu{core}",0),-core)
    return max(os.sched_getaffinity(0),key=available)

def run(conf,repeat,cold):
    engine,pricing,backend,models,clear=conf
    folder=LAT/"_".join(map(str,conf))
    folder.mkdir(exist_ok=True)
    kind="cold" if cold else "warm"
    receipt=folder/f"{kind}_{repeat}.complete.json"
    if receipt.exists():
        assert read(receipt)["protocol"]==RULE
        return
    before=snapshot()
    if before["other_study_jobs"]:
        raise RuntimeError(f"Competing study jobs: {before['other_study_jobs']}")
    core=None
    gpu=None
    if backend=="cpu":
        core=select_cpu(before)
    else:
        idx,name=GPU_INDEX[backend]
        gpu=before["gpus"][idx]
        assert name in gpu["name"] and gpu["vram_free_mib"]>=1200
    attempt=folder/"attempts"/f"{kind}_{repeat}_{time.time_ns()}"
    attempt.mkdir(parents=True)
    trace=LAT/("first_state.json.gz" if cold else "trace.json.gz")
    cmd=[sys.executable,"src/bench_jims_production.py","--trace",str(trace),"--engine",engine,"--pricing",pricing,
         "--device","cuda" if gpu else "cpu","--models",str(models),"--weights",str(OUT/"weights"),
         "--out",str(attempt),"--repeat",str(repeat)]
    if cold:cmd.append("--cold-only")
    if clear:cmd.append("--cold-cache")
    if core is not None:cmd=["taskset","-c",str(core),*cmd]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu["uuid"] if gpu else "",
             OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    print(now(),kind,conf,repeat,flush=True)
    tic=time.monotonic()
    samples=[]
    with (folder/f"{repeat}_{cold}.log").open("a") as log:
        env["JIMS_PROCESS_START_NS"]=str(time.perf_counter_ns())
        proc=subprocess.Popen(cmd,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        while proc.poll() is None:
            started=time.monotonic()
            activities=gpu_activity()
            jobs=other_jobs({os.getpid(),proc.pid})
            samples.append({"utc":now(),"child_fb_mib":sum(r["fb_mib"] for r in activities if r["pid"]==proc.pid),
                            "target_foreign_gpu_sm_percent":sum(r["sm"] for r in activities if gpu and r["device"]==gpu["index"] and r["pid"]!=proc.pid),
                            "other_study_jobs":jobs})
            time.sleep(max(0,2-(time.monotonic()-started)))
    after=snapshot()
    audit={"configuration":conf,"repeat":repeat,"cold":cold,"protocol":RULE,"before":before,"after":after,
           "pinned_logical_cpu":core,"device_uuid":gpu["uuid"] if gpu else None,"workload":samples,
           "elapsed":time.monotonic()-tic,"child_exit":proc.returncode}
    if proc.returncode or after["other_study_jobs"] or any(r["other_study_jobs"] for r in samples):
        dump(attempt/"failed.json",audit)
        raise RuntimeError(f"Benchmark failed or overlapped study compute: {attempt}")
    for f in attempt.iterdir():
        f.replace(folder/f.name)
    dump(receipt,audit)

def main():
    with (OUT/"postrun.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify_lock()
        assert (OUT/"raw_export/export_check.json").exists()
        amendment=OUT/"J5_SHARED_HOST_AMENDMENT.json"
        if not amendment.exists():
            assert not list(LAT.glob("*/*.complete.json"))
            dump(amendment,dict(authorized_by="Coordinator message msg_d849ffd36a0e",created_utc=now(),protocol=RULE,
                                original_F_lock_sha256=sha(OUT/"PREREGISTRATION_LOCKED.json"),
                                trace_sha256=sha(LAT/"trace.json.gz"),runner_sha256=sha(Path(__file__)),
                                decision_kernel_sha256=sha(ROOT/"src/bench_jims_production.py"),
                                devices=GPU_INDEX,closed_loop_data_refit=False,
                                external_cpu_gpu_load="Measured before/after each repeat. External workloads are permitted.",
                                repeats_per_configuration=5,cold_launches_per_configuration=10,timed_calls_per_repeat=10000,
                                additional_native_cache_conditions=2,torch_and_blas_threads=1))
        assert read(amendment)["runner_sha256"]==sha(Path(__file__))
        with gzip.open(LAT/"trace.json.gz","rt") as f:rows=json.load(f)
        assert len(rows)==10000
        if not (LAT/"first_state.json.gz").exists():
            with gzip.open(LAT/"first_state.json.gz","wt") as f:json.dump(rows[:1],f)
        for conf in campaigns():
            if not conf[-1]:
                for repeat in range(10):
                    run(conf,repeat,True)
            for repeat in range(5):
                run(conf,repeat,False)
        summarize()

if __name__=="__main__":
    main()
