"""Monitor the release and finish raw export, complementary inference and isolated timing."""
import concurrent.futures,datetime,fcntl,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(os.environ['JIMS_ROOT']);OUT=ROOT/'results/production'
def call(script,logfile,*args):
    print(datetime.datetime.now(datetime.timezone.utc).isoformat(),script,flush=True)
    with (OUT/logfile).open('a') as f:
        return subprocess.run([sys.executable,'src/'+script,*args],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT).returncode
def wait_files(*files):
    while not all((OUT/name).is_file() for name in files):time.sleep(20)
def main():
    with (OUT/'postrun.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        wait_files('tables/completeness.json')
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            jobs=[]
            for dest,script,log in [('raw_export/export_check.json','jims_raw_export.py','export.log'),('tables/exploratory_pairs.csv.gz','jims_exploratory.py','exploratory.log')]:
                if not (OUT/dest).exists():jobs.append(pool.submit(call,script,log))
            for j in jobs:assert j.result()==0
        wait_files('anchors/tables/replay_verified.json','tables/root_actions.csv','r5_refit/evaluation/anchor_vs_refit.csv')
        if not (OUT/'tables/latency.csv').exists():
            while True:
                rc=call('jims_latency.py','latency_run.log')
                if rc==0:break
                if rc!=75:raise RuntimeError('latency error '+str(rc))
                time.sleep(60)
        assert call('jims_delivery.py','delivery.log')==0
if __name__=='__main__':main()
