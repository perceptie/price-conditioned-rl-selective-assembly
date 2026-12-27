"""Sample host availability and project processes while production is active."""
import csv,datetime,os,subprocess,time
from pathlib import Path
ROOT=Path(os.environ['JIMS_ROOT'])
OUT=ROOT/'results/production'
def sample():
    memory={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        k=line.split(':')[0]
        if k in ('MemTotal','MemAvailable','SwapFree'):memory[k]=int(line.split()[1])
    procs={};roots=set()
    for p in Path('/proc').glob('[0-9]*'):
        try:
            stat=(p/'stat').read_text().rsplit(')',1)[1].split();pid=int(p.name)
            procs[pid]=(int(stat[1]),int(stat[11])+int(stat[12]),int(stat[21]))
            cmd=(p/'cmdline').read_bytes()
            if (p/'cwd').resolve().is_relative_to(ROOT) and (b'src/jims_' in cmd or b'src/train_' in cmd or b'bench_jims_production' in cmd) and pid!=os.getpid():roots.add(pid)
        except (OSError,ValueError):continue
    project=roots.copy()
    while True:
        nxt=project|{pid for pid,(parent,_,_) in procs.items() if parent in project}
        if project==nxt:break
        project=nxt
    lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    row=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),host_load1=os.getloadavg()[0],**memory,project_processes=len(project),project_cpu_ticks=sum(procs[pid][1] for pid in project),project_shared_RSS_sum_kib=sum(procs[pid][2] for pid in project)*os.sysconf('SC_PAGE_SIZE')//1024)
    for i,used,free,util in csv.reader(lines.splitlines()):row.update({f'gpu{i}_used_mib':int(used),f'gpu{i}_free_mib':int(free),f'gpu{i}_sm_pct':int(util)})
    dest=OUT/'resource_trace.csv';existing=dest.exists()
    with dest.open('a') as f:
        w=csv.DictWriter(f,row);w.writeheader() if not existing else None;w.writerow(row)
if __name__=='__main__':
    while not (OUT/'tables/completeness.json').exists():
        sample();time.sleep(30)
