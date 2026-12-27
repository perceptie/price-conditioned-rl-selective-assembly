import unittest
import numpy as np
import torch
from core_model import Model,ledger
from fast_belief import params,arrays
from lg_ppo import Actor,bc_weight,inputs
from solvers import Beliefs,describe,policy,OBS,COM,REJ,ACC
from masc_value import choose
from ariac_cell_sim import Order,cell_decisions

class RoundTwo(unittest.TestCase):
    def test_annealing_and_architecture(self):
        for variant in ('full','no-mask','no-mean','vanilla'):
            w=[bc_weight(i,320,variant) for i in range(320)]
            self.assertTrue(all(a>=b for a,b in zip(w,w[1:])))
            self.assertEqual(w[80:],[0.]*240)
            if variant=='vanilla':self.assertFalse(any(w))
        actor=Actor();self.assertEqual(actor.body[0].out_features,128)
        self.assertEqual(actor.body[3].out_features,128)
        d=describe(Beliefs(Model(),8,2));x,_=inputs(d,'no-mean')
        self.assertTrue((x[:,[6,7,9,13,19,20,23,24,25]]==0).all())

    def test_rejection_ablation_and_tree_masks(self):
        s=Beliefs(Model(),8,321);s.n[:]=1;s.h[:]=7
        s.m[:]=torch.linspace(-3.,3.,321)
        d=describe(s)
        full,val=choose('MASC',s,d)
        self.assertTrue((full==REJ).any())
        self.assertFalse((policy('MASC w/o Paid Replacement',s,d)==REJ).any())
        self.assertFalse((policy('MASC w/o Early Rejection',s,d)==REJ).any())
        self.assertTrue(d['mask'].gather(1,full[:,None]).all())
        self.assertTrue(np.isfinite(val).all())
        self.assertFalse((val>1+1e-8).any())

    def test_high_precision_candidate_can_be_retained_for_multiple_reads(self):
        from dataclasses import replace
        from elp_dp import configurations
        c = replace(configurations()['cell4'], beta=.96)
        s = Beliefs(c, 30, 2)
        s.h[:] = 29
        s.n[:] = 1
        s.m[:] = torch.tensor([0., 3*c.tau], dtype=torch.double)
        d = describe(s)
        self.assertTrue(torch.all(d['mask'][:, OBS] & d['mask'][:, REJ]))
        self.assertFalse(torch.any(d['mask'][:, COM]))
        action, scores = choose('MASC', s, d)
        self.assertEqual(action.tolist(), [OBS, REJ])
        self.assertAlmostEqual(scores[0, REJ], scores[1, REJ])
        self.assertGreater(scores[0, OBS], scores[0, REJ])

    def test_scaled_belief_decision(self):
        c1=Model();c2=Model(a=.2,b=.1,tau=.1,sigma=.05)
        results=[]
        for c in [c1,c2]:
            s=Beliefs(c,8,151);s.h[:]=7;s.n[:]=1
            s.m[:]=torch.linspace(-2.,2.,151,dtype=torch.double)*c.tau
            d=describe(s);a,q=choose('MASC',s,d);results.append((d['features'],a))
        self.assertTrue(torch.allclose(results[0][0],results[1][0],atol=1e-6))
        self.assertTrue(torch.equal(results[0][1],results[1][1]))

    def test_rolling_screen_uses_individual_confidence(self):
        a=Order(0,0,0,8,n=1,m=.19,r=2,locked=[(-.10,1),(-.09,1)])
        b=Order(1,0,1,8,n=1,m=.19,r=2,locked=[(.10,1),(.09,1)])
        acts,_=cell_decisions('Rolling-Heuristic',[a,b],12,[50,50])
        self.assertEqual(acts.tolist(),[REJ,REJ])
        acts,_=cell_decisions('MASC-Cell',[a,b],12,[.01,.01])
        self.assertEqual(acts.tolist(),[4,4])

