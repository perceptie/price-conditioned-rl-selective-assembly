"""A capacity intervention at the event-calendar boundary of frozen hetero.Cell."""
import hashlib
import struct
from ariac_cell_sim import RESOURCE, DURATION

class ArrivalAudit:
    def __init__(self,*args,**kwargs):
        self.arrival_hash=hashlib.sha256()
        super().__init__(*args,**kwargs)

    def schedule(self,t,kind,key,payload=None):
        if kind=='arrival' and t<=self.T:
            self.arrival_hash.update(struct.pack('>Qd',key,t))
        return super().schedule(t,kind,key,payload)

class InfiniteCapacity:
    def fill(self):
        # Every arriving order immediately obtains an exclusive tray.
        if self.backlog:
            assert len(self.backlog)==1 and self.backlog[0][1]==self.now
            self.available.clear()
            self.available.append(self.backlog[0][0])
        super().fill()

    def request(self,o,job):
        assert not o.waiting
        o.waiting=job
        end=self.now+DURATION[job]
        self.util[RESOURCE[job]]+=min(self.T,end)-self.now
        self.schedule(end,'complete',o.key,job)

    def complete(self,o,job):
        # Supply the original completion assertion with the finishing private server.
        # No request enters a shared queue, and tick always observes idle shared capacity.
        res=RESOURCE[job]
        assert self.busy[res] is None and not self.resources[res]
        self.busy[res]=(o.key,job)
        super().complete(o,job)
        assert self.busy[res] is None

    def price(self):
        value=super().price()
        assert value==(0.,0.,0.)
        return value

def resource_mode(base,condition):
    if condition=='shared':
        class Shared(ArrivalAudit,base):
            pass
        return Shared
    if condition=='isolated':
        class Isolated(InfiniteCapacity,ArrivalAudit,base):
            pass
        return Isolated
    raise ValueError(condition)
