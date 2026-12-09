"""Differential physical transitions, hidden-information contract, and shared GPU/CPU ledger."""
import unittest
import numpy as np
import torch
from core_model import Model
from fast_belief import CudaPopulation
from solvers import Beliefs,describe,OBS,COM,REJ,ACC,ABT,probability

@unittest.skipUnless(torch.cuda.is_available(),'CUDA environment requires the designated GPU')
class CudaEnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_all_features_masks_and_hidden_state(self):
        rng=np.random.default_rng(99023)
        for c in (Model(),Model(M=4,b=2**.5),Model(a=.2,b=.15,tau=.1,sigma=.05,old=((0.,.002,.2),)*2)):
            size=128;B=12;cstate=Beliefs(c,B,size)
            cstate.r[:]=torch.arange(size)%c.M;cstate.h[:]=torch.from_numpy(rng.integers(0,9,size))
            cstate.n[:]=torch.from_numpy(rng.integers(1,5,size))
            cstate.m[:]=torch.from_numpy(rng.normal(0,.7*c.tau,size))
            for r in range(c.M):
                mask=cstate.r>r
                n=torch.from_numpy(rng.integers(1,5,size));m=torch.from_numpy(rng.normal(0,.5*c.tau,size))
                cstate.counts[:,r]=torch.where(mask,n,0);cstate.means[:,r]=torch.where(mask,m,0)
                cstate.sm+=torch.where(mask,m,0);cstate.sv+=torch.where(mask,c.v(n.double()),0)
                cstate.p*=torch.where(mask,probability(m,c.v(n.double()),c.gate(r)),1)
            engine=CudaPopulation(c,B,size)
            _,z=engine.z.shape;raw=np.zeros((size,z))
            raw[:,:8]=np.column_stack([cstate.r,cstate.h,cstate.n,cstate.m/c.tau,cstate.sm/c.tau,cstate.sv/c.tau**2,cstate.p,-np.log(cstate.p.numpy())])
            raw[:,12:12+c.M]=cstate.means/c.tau;raw[:,12+c.M:]=cstate.counts
            engine.z.copy_(torch.from_numpy(raw))
            reference=describe(cstate)
            for i in range(2):
                got=engine.features()
                for k in ('mask','legal'):self.assertTrue(torch.equal(reference[k],got[k].cpu()))
                np.testing.assert_allclose(reference['features'],got['features'].cpu(),rtol=1e-5,atol=2e-6)
                engine.z[:,8:11]=torch.randn(size,3,device='cuda',dtype=torch.double)

    def test_frozen_truth_and_nonrefundable_reads(self):
        c=Model(b=10.);e=CudaPopulation(c,4,3);e.z[:,9]=torch.tensor([.2,.35,4.],device='cuda')
        noise=torch.zeros(3,5,device='cuda');noise[2,0]=-7.6
        e.step(torch.full((3,),OBS,device='cuda'),noise)
        np.testing.assert_allclose(e.z[:,3].cpu(),[.16,.28,.16],atol=1e-6)
        e.step(torch.tensor([COM,REJ,COM],device='cuda'),noise)
        np.testing.assert_array_equal(e.z[:,1].cpu(),[3,3,3])
        np.testing.assert_array_equal(e.z[:,0].cpu(),[1,0,1])
        np.testing.assert_allclose(e.z[:,8].cpu(),[.2,0.,4.],atol=1e-6)
        # Advance physical delivery on terminal rows; contracting a true
        # out-of-tolerance component makes the sampled reward zero.
        self.assertTrue(e.features()['mask'][[0,2],ACC].all())
        reward=e.step(torch.tensor([ACC,ABT,ACC],device='cuda'),noise)
        np.testing.assert_array_equal(reward.cpu(),[1,0,0])

