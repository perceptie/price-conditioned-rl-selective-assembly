import math,tempfile,unittest
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from core_model import Model,frontier,ledger,mass,quality,water
from elp_dp import GridDP
from solvers import OBS,COM,REJ,ACC,ABT,Beliefs,describe,policy

class SolverTests(unittest.TestCase):
    def test_paired_signed_rank_handles_ties_and_zeroes(self):
        from evaluate import paired
        _,p,w,l=paired(np.array([0.,1.,2.,2.]),np.zeros(4))
        self.assertEqual((w,l),(3,0))
        self.assertEqual(p,.25)
        self.assertEqual(paired(np.ones(3),np.ones(3))[:2],(1.,1.))

    def test_same_ledger_mean_changes_commit_and_read_is_sunk(self):
        s=Beliefs(Model(beta=.75),6,2)
        s.n[:]=1;s.h[:]=5;s.m=torch.tensor([0.,.075],dtype=torch.float64)
        d=describe(s)
        self.assertTrue(d["mask"][:,[OBS,COM]].all())
        # The first-round heuristic switched near 0.075. The new policy has
        # different switching boundaries; require both actions within a single
        # feasible count layer, with only the observed mean changing.
        witnessed=False
        for B in (6,8,12):
            for n in (1,2,3):
                probe=Beliefs(Model(beta=.75),B,121)
                probe.n[:]=n;probe.h[:]=B-n
                probe.m[:]=torch.linspace(0.,2.4,121)
                info=describe(probe);both=info["mask"][:,OBS]&info["mask"][:,COM]
                actions=policy("MASC",probe,info)[both]
                witnessed |= bool((actions==COM).any() and (actions==OBS).any())
        self.assertTrue(witnessed,"no mean-conditioned Observe/Commit boundary")
        s.next(torch.tensor([REJ,REJ]),innovation=torch.zeros(2))
        self.assertEqual(s.h.tolist(),[5,5]);self.assertEqual(s.n.tolist(),[0,0])
        self.assertTrue((s.m==0).all())

    def test_zero_budget_and_static_floor(self):
        c=Model(M=4,b=8.,a=8.,beta=.9)
        for B in (0,1,3):
            s=Beliefs(c,B,2)
            d=describe(s)
            self.assertTrue(torch.isfinite(d["features"]).all())
            self.assertTrue((policy("Static Equal-Split",s,d)==COM).all())

    def test_aligned_one_read_against_continuous_solution(self):
        from scipy.optimize import brentq
        from scipy.special import ndtr
        c=Model(beta=.55)
        def q(m):return quality(c.cells([0.,m],[0,1]),c.b)
        radius=brentq(lambda m:q(m)-c.beta,0,3)
        expected=2*ndtr(radius/math.sqrt(c.v(0)-c.v(1)))-1
        with tempfile.TemporaryDirectory() as tmp:
            answer=GridDP(c,1,161,Path(tmp),align=True).solve()[1,0]
        self.assertLess(abs(answer-expected),.015)
        # Isolate the final-stage transition. The immediately committed
        # candidate remains at posterior mean zero.
        with tempfile.TemporaryDirectory() as tmp:
            child=GridDP(c,1,161,Path(tmp),align=True).solve((0,))[1,0,80]
        self.assertLess(abs(child-expected),.0005)

    def test_exchange_gap_boundary(self):
        c=Model(M=3,beta=.82)
        self.assertEqual(frontier(3,0.,1.,c),4)
        n,h=1,4
        self.assertEqual(math.ceil(h/2),n+1)
        self.assertAlmostEqual(c.v(n)+water(2,h,c),c.v(n+1)+water(2,h-1,c))
        for k in [2,3,4,8]:
            for n in range(5):
                for h in range(1,13):
                    diff=c.v(n)+water(k-1,h,c)-c.v(n+1)-water(k-1,h-1,c)
                    self.assertEqual(diff>1e-12,math.ceil(h/(k-1))>=n+2)

    def test_scalar_tensor_ledger(self):
        for M in (2,3,4):
            model=Model(M=M,beta=.85)
            s=Beliefs(model,9,45)
            rng=np.random.default_rng(9+M)
            s.n=torch.from_numpy(rng.integers(0,5,45));s.r=torch.from_numpy(rng.integers(0,M,45))
            s.h=torch.from_numpy(rng.integers(0,6,45));s.m=torch.from_numpy(rng.normal(size=45))
            s.sv=torch.from_numpy(rng.uniform(0,.15,45));s.p=torch.from_numpy(rng.uniform(.8,1.,45))
            d=describe(s)
            for i in range(45):
                cut=ledger(model,M-s.r[i].item(),s.n[i].item(),s.m[i].item(),s.h[i].item(),s.sv[i].item(),s.p[i].item())
                for a,key in [(OBS,"observe_cut"),(REJ,"reject_cut"),(COM,"commit_cut")]:
                    self.assertEqual(d["mask"][i,a].item(),not cut[key])

    def test_grid_bellman_against_unpruned_recursion(self):
        for M,B in [(2,4),(3,4)]:
            c=Model(M=M,beta=.72)
            with tempfile.TemporaryDirectory() as tmp:
                solver=GridDP(c,B,9,Path(tmp))
                vals=solver.solve()
                @lru_cache(None)
                def oracle(fixed,n,i,h,obj):
                    m=solver.x[i]
                    choices=[0.]
                    if h:
                        choices.append(sum(w*oracle(fixed,n+1,j,h-1,obj) for j,w in enumerate(solver.pmat[n][:,i]) if w))
                    if n:choices.append(oracle(fixed,0,solver.center,h,obj))
                    row=fixed+((n,i),)
                    if len(row)<M:choices.append(oracle(row,0,solver.center,h,obj))
                    else:
                        q=terminal(row)
                        if q>=c.beta:choices.append(1. if obj==0 else q)
                    return max(choices)
                @lru_cache(None)
                def terminal(row):
                    mm=[solver.x[j] for _,j in row]
                    nn=[n for n,_ in row]
                    cells=c.cells(mm,nn)
                    # Invoke full integration only for potentially qualifying cells.
                    from core_model import bounds
                    mus,vs,aa=np.asarray(cells).T
                    if bounds(mus,vs,aa,c.b)[1]<c.beta:return 0.
                    from core_model import spectral_batch
                    if M==3:return float(spectral_batch(mus,vs,aa,c.b,512))
                    return quality(cells,c.b)
                for obj in [0,1]:
                    self.assertAlmostEqual(vals[B,obj],oracle((),0,solver.center,B,obj),places=7)
if __name__=="__main__":unittest.main()
