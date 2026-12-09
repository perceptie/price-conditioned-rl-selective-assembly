"""Causal reflected continuous-time station workloads and exact bin integrals."""
from dataclasses import dataclass
import numpy as np
import math

RES = ('inspection','transfer','weld')

@dataclass(frozen=True)
class Params:
    u_insp: float
    u_trans: float
    gamma_q: float
    eta: float
    kappa: float
    z_0: float
    q_0: int

class PDController:
    def __init__(self, params, capacity, horizon, track=False):
        self.capacity = capacity
        self.p = params
        self.targets = (params.u_insp, params.u_trans, params.u_trans)
        self.clock = 0.
        self.z = [0.]*3
        self.area = np.zeros((math.ceil(horizon/20),3)) if track else None

    def prices(self, queues):
        p = self.p
        return tuple(p.eta*max(0.,z-p.z_0) + p.kappa*max(0,len(queues[r])/self.capacity[r]-p.q_0)
                     for r,z in zip(RES,self.z))

    def advance(self, t, busy, queues):
        if t == self.clock:
            return
        assert self.clock < t
        p = self.p
        for i,r in enumerate(RES):
            q = len(queues[r])/self.capacity[r]
            slope = len(busy[r])/self.capacity[r] + p.gamma_q*q - self.targets[i]
            z = self.z[i]
            if self.area is not None:
                l = self.clock
                while l < t:
                    j = int(l//20)
                    h = min(t,(j+1)*20.)
                    x = z + slope*(l-self.clock) - p.z_0
                    y = z + slope*(h-self.clock) - p.z_0
                    pos = (max(x,0.)+max(y,0.))*(h-l)/2
                    if x*y < 0:
                        pos *= max(x,y)/abs(y-x)
                    self.area[j,i] += p.eta*pos + p.kappa*max(q-p.q_0,0)*(h-l)
                    l = h
            self.z[i] = max(0.,z+slope*(t-self.clock))
        self.clock = t

