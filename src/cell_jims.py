"""Causal multi-server manufacturing cell, with one continuous event calendar."""
from collections import deque
import heapq, math
import numpy as np
from scipy.special import ndtri
import ariac_cell_sim as sim
from cell import CASES, arrivals, service_draw
from evaluate import uniform
from pd_controller_v4 import PDController, RES, Params

GAINS=Params(.72,1.,.08,.004,.002,3.,1)
REF={'ref00','ref10','ref01','ref11','campaign'}
def segments(tag):
    windows=('ref00','ref11','ref1minus') if tag=='campaign' else (tag,)
    for i,name in enumerate(windows):
        base=480*i
        for end,gap,bias in ((160,12,0),(320,6 if name.startswith('ref1') else 12,-.05 if name=='ref1minus' else .05 if name[-1]=='1' else 0),(480,12,0)):
            yield base+end,gap,bias
def reference_arrivals(seed,intervals):
    t=0.;times=[];j=0
    while j<len(intervals):
        hazard=-math.log(float(uniform(seed,len(times),0,0,0,4)))
        while j<len(intervals):
            end,gap,_=intervals[j]
            residual=(end-t)/gap
            if hazard<residual:
                t+=hazard*gap;times.append(t);break
            hazard-=residual;t=end;j+=1
    return times
def reference_noise(seed,ref):
    # Address above the 55-bit production-address namespace before mixing.
    mask=(1<<64)-1
    key=((1<<63)+ref+seed*0x9E3779B97F4A7C15)&mask
    key=((key^(key>>30))*0xBF58476D1CE4E5B9)&mask
    key=((key^(key>>27))*0x94D049BB133111EB)&mask
    return .05*float(ndtri((((key^(key>>31))>>11)+.5)/2**53))

class Cell(sim.Shift):
    def __init__(self,seed,tag,gains=GAINS,*,capacity=(1,1,1),cfg=None,calibrate=True,trace=False,recovery_limits=None):
        if len(capacity)!=3 or any(type(c) is not int or c<1 for c in capacity):raise ValueError(capacity)
        self.tag=tag;self.capacity=dict(zip(RES,capacity))
        self.actual_busy=np.zeros(3)
        self.reference=tag in REF
        self.intervals=list(segments(tag)) if self.reference else []
        cfg=cfg or ((float(self.intervals[-1][0]),12.,32,3) if self.reference else CASES['busy_inf' if tag=='busy64' else tag])
        schedule=reference_arrivals(seed,self.intervals) if self.reference else arrivals(seed,cfg[0]) if tag=='burst' else None
        super().__init__(seed,cfg,trace=trace,arrival_override=schedule)
        self.cv=.35 if tag=='slow' else .5 if tag in ('cv16','cv32') else 0.
        self.busy={r:{} for r in RES}
        self.free={r:set(range(c)) for r,c in self.capacity.items()}
        self.pd=PDController(gains,self.capacity,self.T,True) if gains else None
        self.calibrate=calibrate;self.readings=deque(maxlen=4);self.reference_log=[]
        self.admissions={};self.flow=[];self.last_t=0.;self.cell_wip=0.;self.system_wip=0.;self.peak_wip=0
        self.outside=0;self.queried=0;self.last_observed={};self.ref_work=0.
        self.recovery_limits=recovery_limits;self.windows=[]
        self.queue_area=np.zeros((math.ceil(self.T/20),3))
        if self.reference:
            for index,t in enumerate(range(0,int(self.T),30)):self.schedule(float(t),'reference',index)
        if tag=='campaign':
            for t in (480.,960.):self.schedule(t,'window',0)

    def bias(self):
        return next((bias for end,_,bias in self.intervals if self.now<end),0.)
    def observed_reading(self,o,x):
        value=super().observed_reading(o,x)
        if not self.reference:return value
        estimate=sum(self.readings)/len(self.readings) if self.readings and self.calibrate else 0.
        self.log('correction',o.key,version=len(self.reference_log),estimate=estimate)
        return value+self.bias()-estimate
    def fill(self):
        while self.backlog and self.available:
            key,t=self.backlog.popleft()
            self.admissions[key]=self.now
            o=sim.Order(key,t,self.available.popleft(),self.B)
            self.orders[key]=o;self.log('admit',key,tray=o.tray);self.schedule(self.now,'decide',key)
    def release(self,o):
        self.admissions.pop(o.key)
        super().release(o)
    def price(self):
        return self.pd.prices(self.resources) if self.pd else (0.,0.,0.)
    def public_state(self):
        return [len(self.busy[r])/self.capacity[r] for r in RES]+[len(self.resources[r])/self.capacity[r] for r in RES]+[self.now/self.T]
    def tick(self,t):
        if t==self.last_t:return
        dt=t-self.last_t
        assert dt>0
        if self.pd:self.pd.advance(t,self.busy,self.resources)
        self.actual_busy+=dt*np.array([len(self.busy[r]) for r in RES])
        self.cell_wip+=dt*len(self.orders);self.system_wip+=dt*(len(self.orders)+len(self.backlog))
        self.peak_wip=max(self.peak_wip,len(self.orders))
        left=self.last_t
        queue=np.array([len(self.resources[r]) for r in RES])
        while left<t:
            bin_id=int(left//20)
            end=min(t,(bin_id+1)*20.)
            self.queue_area[bin_id]+=queue*(end-left);left=end
        self.last_t=t
    def start(self,res):
        q=self.resources[res]
        while self.free[res] and q:
            i=max(range(len(q)),key=lambda j:(q[j][1]=='reference',0 if q[j][1]=='reference' else self.orders[q[j][0]].priority))
            key,job,requested=q[i];del q[i]
            server=min(self.free[res]);self.free[res].remove(server)
            self.busy[res][server]=(key,job)
            duration=1.2 if job=='reference' else sim.DURATION[job]
            if self.cv:
                o=self.orders[key];channel={'read':2,'place':3,'recycle':5,'finish':6}[job]
                draw=service_draw(self.seed,key,o.r,o.j,o.n+1 if job=='read' else 0,channel)
                sigma=math.sqrt(math.log1p(self.cv*self.cv))
                mean=2.4 if self.tag=='slow' and job=='read' and self.now>=240 else duration
                duration=mean*math.exp(sigma*draw-.5*sigma*sigma)
            end=self.now+duration
            used=min(self.T,end)-self.now
            self.util[res]+=used
            if job=='reference':self.ref_work+=used
            self.log('start',key,resource=res,operation=job,server=server,requested=requested)
            self.schedule(end,'complete',key,(res,server,job))
    def complete_event(self,key,payload):
        res,server,job=payload
        assert self.busy[res].pop(server)==(key,job)
        self.free[res].add(server)
        if job=='reference':
            value=self.bias()+reference_noise(self.seed,key)
            self.readings.append(value);self.reference_log.append((key,30.*key,self.now,value))
            self.start(res);return
        o=self.orders[key];assert o.waiting==job
        o.waiting='';self.log('end',key,resource=res,server=server,operation=job)
        self.start(res)
        if job=='read':self.num['read_done']+=1
        if job=='finish':
            t=self.admissions[key]
            self.flow.append((t-o.created,self.now-t,self.now-o.created))
        self.finish_operation(o,job)
    def advance(self):
        while self.queue and self.queue[0][0]<=self.T:
            t,_,kind,key,payload=heapq.heappop(self.queue);self.tick(t);self.now=t
            if kind=='arrival':
                self.num['arrived']+=1;self.backlog.append((key,t));self.log('arrival',key);self.fill()
                if self.arrival_override is None:
                    dt=-self.gap*math.log(float(sim.uniform(self.seed,key,0,0,0,4)))
                    self.schedule(t+dt,'arrival',key+1)
                elif key<len(self.arrival_override):self.schedule(self.arrival_override[key],'arrival',key+1)
            elif kind=='complete':self.complete_event(key,payload)
            elif kind=='reference':
                self.resources['inspection'].append((key,'reference',self.now));self.start('inspection')
            elif kind=='window':self.windows.append(self.snapshot(t))
            elif kind=='decide':return self.orders[key]
            else:raise ValueError(kind)
        self.tick(self.T)
        return None
    def snapshot(self,t):
        last=self.windows[-1] if self.windows else {}
        duration=t-last.get('time',0.)
        cumulative=dict(time=t,Q=self.num['qualified'],L=self.num['delivered'],A=self.num['arrived'],in_cell=len(self.orders),
                        backlog=len(self.backlog),queues=[len(self.resources[r]) for r in RES],Z=list(self.pd.z) if self.pd else None,
                        cell_wip_area=self.cell_wip,system_wip_area=self.system_wip,busy_seconds=self.actual_busy.tolist(),
                        reads=self.num['read_done'])
        q,l,a=[cumulative[k]-last.get(k,0) for k in ('Q','L','A')]
        reads=cumulative['reads']-last.get('reads',0)
        flow=self.flow[last.get('L',0):]
        cumulative['window']=dict(duration=duration,Q=q,L=l,A=a,Y=q/l if l else None,defect=(1-q/l) if l else None,
                                  reads=reads,reads_per_qualified=reads/q if q else None,
                                  in_cell_wip=(self.cell_wip-last.get('cell_wip_area',0.))/duration,
                                  system_wip=(self.system_wip-last.get('system_wip_area',0.))/duration,
                                  util=((self.actual_busy-np.array(last.get('busy_seconds',[0.,0.,0.])))/duration/np.array([self.capacity[r] for r in RES])).tolist(),
                                  censored=len(self.orders)+len(self.backlog))
        for i,name in enumerate(('wait_to_admit','admit_to_weld','flow_total')):
            values=[r[i] for r in flow]
            cumulative['window'][name+'_p50_p95']=np.quantile(values,[.5,.95]).tolist() if values else None
        return cumulative
    def recovery(self):
        if self.tag!='campaign' or self.recovery_limits is None:return None
        limit_price,limit_queue=self.recovery_limits
        price=self.pd.area[:,0]/20 if self.pd else np.zeros(len(self.queue_area))
        inside=(price<=limit_price)&(self.queue_area[:,0]/20<=limit_queue)
        outputs=[]
        for end,stop in [(800,960),(1280,1440)]:
            recovered=next(((j+3)*20-end for j in range(end//20,stop//20-2) if inside[j:j+3].all()),None)
            outputs.append(dict(seconds=recovered,censored=recovered is None))
        return outputs
    def row(self):
        d=super().row();q,l,a=d['qualified'],d['delivered'],d['arrived']
        assert 0<=q<=l<=a and len(self.orders)<=self.trays
        ages=[self.T-o.created for o in self.orders.values()]+[self.T-t for _,t in self.backlog]
        for r,c in self.capacity.items():
            assert len(self.busy[r])+len(self.free[r])==c and 0<=self.util[r]<=c*self.T+1e-8
            d[r+'_util']=self.util[r]/self.T/c
        y=q/l if l else None
        d.update(Q=q,L=l,A=a,Y=y,defect=None if y is None else 1-y,reads=self.num['read_done'],admitted=a-len(self.backlog),
                 reads_per_qualified=self.num['read_done']/q if q else None,in_cell_wip=self.cell_wip/self.T,system_wip=self.system_wip/self.T,
                 wip_peak=self.peak_wip,censored_n=len(ages),censored_age_sum=sum(ages),censored_age_p95=float(np.quantile(ages,.95)) if ages else None,
                 reference_completed=len(self.reference_log),reference_busy_seconds=self.ref_work,reference_pending=sum(job=='reference' for _,job,_ in self.resources['inspection']),
                 ood_price_fraction=self.outside/self.queried if self.queried else None,
                 mean_queue=(self.queue_area.sum(0)/self.T).tolist(),windows=self.windows+[self.snapshot(self.T)],recovery=self.recovery())
        for i,name in enumerate(('wait_to_admit','admit_to_weld','flow_total')):
            values=[r[i] for r in self.flow]
            for suffix,fun in [('mean',np.mean),('p50',np.median),('p95',lambda x:np.quantile(x,.95))]:
                d[name+'_'+suffix]=float(fun(values)) if values else None
        return d

def simulate(shifts,controller,observer=None):
    active=list(shifts)
    while active:
        jobs=[(s,s.advance()) for s in active]
        jobs=[(s,o) for s,o in jobs if o is not None]
        if not jobs:break
        active,orders=map(list,zip(*jobs))
        actions,priority,prices=controller.decide(active,orders)
        if observer:observer(active,orders,actions,priority,prices)
        for s,o,a,p,rho in zip(active,orders,actions,priority,prices,strict=True):
            s.outside+=int(any(v>cap for v,cap in zip(rho,(.25,.15,.075))));s.queried+=1
            o.priority=float(p);s.act(o,int(a))
    return [s.row() for s in shifts]
