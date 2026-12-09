import itertools, sys, types, unittest, zipfile
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
from math import sqrt
import numpy as np
from core_model import Model, bounds, frontier, ledger, quality, water, spectral_batch, qualifies_many


class CoreTests(unittest.TestCase):
    diagnostics={}
    def test_water(self):
        for k in [1,2,3,4]:
            for t in range(9):
                choices=[sum(Model().v(n) for n in tup) for tup in itertools.product(range(t+1),repeat=k) if sum(tup)==t]
                self.assertAlmostEqual(water(k,t,Model()),min(choices),places=13)

    def test_rational_full_and(self):
        archive=Path(__file__).resolve().parents[2]/"inputs/frozen/experiments_v2/inputs/ESM_1_20261011.zip"
        with zipfile.ZipFile(archive) as z:
            blob=z.read(next(n for n in z.namelist() if n.endswith("balanced/source/quality_risk.py")))
        ref=types.ModuleType("siic_rational_reference")
        ref.__file__=str(archive)
        sys.modules[ref.__name__]=ref
        exec(compile(blob,"archived_quality_risk.py","exec"),ref.__dict__)
        records=[]
        for mm,v in [((F(1,25),)*4,F(1,2000)),((F(19,100),-F(19,100))*2,F(1,5000))]:
            refq=ref.analytic_quality(mm,(v,)*len(mm))
            marg=refq["all_individual_mass"]
            group=refq["sum_only"]
            lo=max(refq["quality"].lower,marg.lower+group.lower-1)
            hi=refq["quality"].upper
            if mm[0]==F(19,100):
                # With both positive cells legal their sum is at most .40.
                # An upper sum failure requires the two negative cells to
                # exceed -.25; symmetry gives the opposite tail as well.
                tail=ref.normal_cdf(-F(13,100),2*v).upper
                lo=max(lo,marg.lower-2*tail)
            val=quality([(float(m),float(v),.2) for m in mm],.15)
            self.assertLess(float(hi-lo),1e-7)
            error=max(abs(val-float(hi)),abs(val-float(lo)))
            records.append(dict(value=val,rational_lower=str(lo),rational_upper=str(hi),certified_max_abs_error=error))
            self.assertLess(error,1e-7)
        self.diagnostics["rational_quality"]=records

    def test_asymmetric_and_old(self):
        from scipy.integrate import quad
        from scipy.special import ndtr
        cells=[(.06,.002,.2),(-.18,.003,.2),(.11,.005,.15)]
        val=quality(cells,.15)
        m,v,a=cells[0]
        def integ(x):
            from core_model import two_quality
            # independent nested 2-D reference conditional on first coordinate
            m2,v2,a2=cells[1];m3,v3,a3=cells[2]
            def inner(y):
                lo,hi=max(-a3,-.15-x-y),min(a3,.15-x-y)
                if hi<=lo:return 0.
                return np.exp(-.5*(y-m2)**2/v2)/sqrt(2*np.pi*v2)*(ndtr((hi-m3)/sqrt(v3))-ndtr((lo-m3)/sqrt(v3)))
            pts=[z for z in [-.15-x-a3,-.15-x+a3,.15-x-a3,.15-x+a3] if -a2<z<a2]
            return quad(inner,-a2,a2,points=pts,epsabs=1e-12)[0]*np.exp(-.5*(x-m)**2/v)/sqrt(2*np.pi*v)
        self.assertAlmostEqual(val,quad(integ,-a,a,epsabs=1e-11)[0],places=8)
        mm,vv,aa=np.asarray(cells).T
        np.testing.assert_array_equal(qualifies_many(mm[None,:],vv,aa,.15,val+np.array([1e-6])),[False])
        self.assertTrue(qualifies_many(mm[None,:],vv,aa,.15,val-1e-6)[0])

    def test_exhaustive_no_false_negatives(self):
        tested=[0]*4
        state_counts=[]
        def check(c,B):
            @lru_cache(None)
            def terminal(hist):
                mm,vv,aa=np.asarray(c.cells([x[1] for x in hist],[x[0] for x in hist])).T
                return bool(qualifies_many(mm[None,:],vv,aa,c.b,c.beta)[0])
            @lru_cache(None)
            def search(fixed,n,m,h):
                k=c.M-len(fixed)
                full=fixed+((n,m),)
                cells=c.cells([x[1] for x in full],[x[0] for x in full])
                old_and_fixed=cells[:-1]
                from core_model import mass
                vf=sum(v for _,v,_ in old_and_fixed)
                pf=np.prod([mass(mu,v,a) for mu,v,a in old_and_fixed])
                cut=ledger(c,k,n,m,h,vf,pf)
                # Return all reachable eventual successes as maximum discarded
                # paid reads. -1 means no accepting descendant.
                com=search(full,0,0.,h) if k>1 else -1
                rej=search(fixed,0,0.,h) if n else -1
                if rej>=0:rej+=n
                obs=-1
                if h:
                    step=sqrt(c.v(n)-c.v(n+1))
                    obs=max(search(fixed,n+1,round(m+z*step,8),h-1) for z in (-1,0,1))
                best=max(com,rej,obs,0 if k==1 and terminal(full) else -1)
                for j,(flag,result) in enumerate(zip(("global_infeasible","reject_cut","commit_cut","observe_cut"),(best,rej,com,obs))):
                    if cut[flag]:
                        tested[j]+=1
                        self.assertLess(result,0,(fixed,n,m,h,flag))
                if best>=0:self.assertLessEqual(best,cut["discard_slack"])
                return best
            result=search((),0,0.,B)
            state_counts.append(dict(M=c.M,B=B,beta=c.beta,states=search.cache_info().currsize,maximum_discarded_reads_on_success=result))
            return result
        for m,B in [(2,5),(3,4)]:
            for beta in (.55,.79,.92):
                self.assertIsInstance(check(Model(M=m,beta=beta),B),(int,np.integer))
        self.assertTrue(all(x>0 for x in tested))
        self.diagnostics["small_dp"]=dict(instances=state_counts,cut_cases_checked=tested,false_negatives=0)
if __name__=="__main__":unittest.main()
