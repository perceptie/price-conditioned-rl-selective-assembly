"""Choose visible physical GPUs by capability and current memory headroom."""
import argparse,csv,subprocess
def inventory():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,compute_cap,memory.free','--format=csv,noheader,nounits'],text=True)
    return [dict(index=int(i),uuid=u.strip(),name=n.strip(),cap=c.strip(),free_mib=int(m)) for i,u,n,c,m in csv.reader(raw.splitlines())]
def pick(cap,min_mib):
    fits=[r for r in inventory() if r['cap']==cap and r['free_mib']>=min_mib]
    if not fits:raise RuntimeError(f'No compute capability {cap} device currently has {min_mib} MiB free')
    return max(fits,key=lambda r:r['free_mib'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cap');p.add_argument('--min-mib',type=int,default=1600);p.add_argument('--field',choices=['index','uuid'],default='uuid')
    a=p.parse_args();print(pick(a.cap,a.min_mib)[a.field])
