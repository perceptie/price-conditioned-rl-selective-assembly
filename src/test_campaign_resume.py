"""Checkpoint the continuous calendar at a live decision and replay its suffix."""
import json,pickle
from pathlib import Path
from cell_jims import Cell,simulate
from policy_registry import Controller
def test():
    ctl=Controller('PD-SP-MASC');s=Cell(1000000,'campaign',trace=True,recovery_limits=(.1,2.))
    while True:
        order=s.advance()
        if s.now>=480.:break
        act,p,_=ctl.decide([s],[order]);order.priority=float(p[0]);s.act(order,int(act[0]))
    restored,key=pickle.loads(pickle.dumps((s,order.key)))
    assert restored.now==s.now and len(s.reference_log)>0 and len(s.windows)==1
    for current in (s,restored):
        o=current.orders[key];act,p,_=ctl.decide([current],[o]);o.priority=float(p[0]);current.act(o,int(act[0]))
    a,b=simulate([s,restored],ctl)
    assert a==b and s.timeline==restored.timeline and s.reference_log==restored.reference_log
    Path('results/verification/campaign_resume.json').write_text(json.dumps(dict(seed=s.seed,events=len(s.timeline),references=len(s.reference_log),Q=a['Q'],L=a['L'],A=a['A'],exact=True)))
if __name__=='__main__':test()
