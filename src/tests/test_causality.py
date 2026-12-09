import unittest
import torch
from ariac_cell_sim import Shift,simulate,view
from evaluate import latent,measurement
from ariac_cell_sim import CELL

class CausalityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_future_orders_and_cutoff(self):
        cfg=(20.,3.,10,2)
        def run(arr):
            s=Shift(44,cfg,True,arr)
            simulate("MASC-Cell",[s])
            return s
        a=run([4.,7.,11.,18.,100.])
        b=run([4.,7.,11.,1000.])
        self.assertEqual([e for e in a.timeline if e["time"]<18],[e for e in b.timeline if e["time"]<18])
        self.assertEqual(a.row()["arrived"],5)
        row=a.row()
        self.assertEqual(row["arrived"],row["delivered"]+row["aborted"]+row["in_flight"]+row["backlog"])
        # The horizon-aware controller can abort all five orders. A controller
        # still servicing them must expose WIP at the same cutoff.
        policy_fixed=Shift(44,cfg,True,[4.,7.,11.,18.,100.])
        simulate("FIFO-Fixed",[policy_fixed])
        self.assertGreater(policy_fixed.row()["in_flight"]+policy_fixed.row()["backlog"],0)
        self.assertTrue(all(e["time"]<=20 for e in a.timeline))

    def test_horizon_does_not_credit_unfinished_processing(self):
        s=Shift(15,(.6,10.,8,2),True,[100.])
        simulate("FIFO-Fixed",[s])
        self.assertEqual(s.row()["delivered"],0)
        self.assertEqual(s.row()["in_flight"],1)
        self.assertEqual(s.row()["inspection_util"],1.)
        self.assertFalse(any(e["event"] in ("end","reading","lock","delivery") for e in s.timeline))

    def test_no_overlap_unique_reads_locked_cells_and_pairing(self):
        traces=[]
        for pol in ("FIFO-Fixed","MASC-Cell","Static-Split"):
            s=Shift(43,(100.,7.,12,3),True)
            simulate(pol,[s])
            traces.append(s.timeline)
            arrivals={};busy={};locked=set();read=set()
            for e in s.timeline:
                key=e["order"];t=e["time"];kind=e["event"]
                if kind=="arrival":arrivals[key]=t
                self.assertLessEqual(arrivals[key],t)
                if kind=="start":
                    self.assertNotIn(e["resource"],busy);self.assertLessEqual(e["requested"],t)
                    busy[e["resource"]]=(key,e["operation"])
                if kind=="end":self.assertEqual(busy.pop(e["resource"]),(key,e["operation"]))
                if kind=="lock":
                    self.assertNotIn((key,e["stage"]),locked);locked.add((key,e["stage"]))
                if kind=="reading":
                    self.assertNotIn((key,e["stage"]),locked)
                    addr=(key,e["stage"],e["candidate"],e["read"])
                    self.assertNotIn(addr,read);read.add(addr)
                    x=latent(CELL,43,*addr[:3],"")
                    self.assertEqual(e["value"],measurement(CELL,43,*addr,x,""))
                if kind=="delivery":self.assertEqual(sum(k==key for k,r in locked),4)
        arr=lambda ts:[(e["order"],e["time"]) for e in ts if e["event"]=="arrival"]
        self.assertEqual(arr(traces[0]),arr(traces[1]))
        def readings(ts):
            return {(e["order"],e["stage"],e["candidate"],e["read"]):e["value"] for e in ts if e["event"]=="reading"}
        aa,bb=map(readings,traces[:2])
        self.assertGreater(len(aa.keys()&bb.keys()),2)
        self.assertTrue(all(aa[k]==bb[k] for k in aa.keys()&bb.keys()))

    def test_policy_observation_excludes_truth(self):
        s=Shift(2,(10.,5.,8,2))
        o=s.advance()
        before=view([o],8)
        o.truth=[12345.]
        after=view([o],8)
        for field in ("m","n","r","h","sv","sm","p","counts","means"):
            self.assertTrue(torch.equal(getattr(before,field),getattr(after,field)))
if __name__=="__main__":unittest.main()
