"""Prespecified logical designs and identical physical-cell deduplication."""
import hashlib, itertools, json, os
from dataclasses import asdict,dataclass,replace
from pathlib import Path
from policy_registry import POLICIES,SEEDS
from frontier import GRID
ROOT=Path(os.environ['JIMS_ROOT'])
OUT=ROOT/'results/production'
NOM=('light8','light16','busy8','busy16','busy32','busy64','overload16')
CORE=NOM+('burst','slow','cv16','cv32')
REF=('ref00','ref10','ref01','ref11','campaign')
CROSS=('busy8','busy64','slow','ref11')
CLOUD=('busy16','busy64','overload16','ref11')
CAL=('light8','busy8','busy16','busy64','overload16')
CAND=tuple((i,t,0.) for i,t in list(itertools.product((0.,.0125,.025),repeat=2))+[(.0375,0.),(.0375,.0125)])
SPLIT={'S':(1000000,20),'V4V':(1000100,50),'F':(1029100,200),'O':(729100,200),'H':(929100,200)}
ABL=('no_switch','old_sampler','no_anchor','no_curriculum','price_blind')
def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False));tmp.replace(path)
def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
def nominal(t):return t if t in NOM else 'busy16' if t=='cv16' else 'busy32'
@dataclass(frozen=True)
class Physical:
    split:str
    tag:str
    control:str
    ids:tuple=tuple(SEEDS)
    recipe:str='full'
    price:tuple|None=None
    capacity:tuple=(1,1,1)
    trays:int=3
    cal:bool=True
    action:bool=True
    priority:bool=True
    def key(self):
        fields=asdict(self)
        if self.price is not None:fields['price']=tuple(float(v) for v in self.price)
        return hashlib.sha256(json.dumps(fields,sort_keys=True).encode()).hexdigest()[:24]
    def file(self):return OUT/'cells'/self.split/(self.key()+'.json.gz')
def physical(s,t,p,selected=None,ids=SEEDS,price=None,**extra):
    extra.setdefault('trays',2 if t in ('light8','light16') else 3)
    if p.startswith(('Pooled','Matched')):
        engine=p.split('SP-',1)[1];mode=p.split('-',1)[0]
        if price is None:price=selected[engine]['pooled'] if mode=='Pooled' else selected[engine]['matched'][nominal(t)]
        p='Pooled-SP-'+engine
    return Physical(s,t,p,tuple(ids),price=tuple(price) if price is not None else None,**extra)
def development(engines=('MASC','LG-PPO')):
    for e in engines:
        for t,i in itertools.product(NOM,range(len(CAND))):
            yield ('J1price',e,t,str(i)),physical('V4V',t,'Pooled-SP-'+e,price=CAND[i])
        for t,i in itertools.product(CLOUD,range(len(GRID))):
            yield ('J4','V4V',e,t,str(i)),physical('V4V',t,'Pooled-SP-'+e,price=GRID[i])
def variants(p):
    return [('deploy',tuple(SEEDS))]+([(str(i),(i,)) for i in SEEDS] if p in POLICIES[6:] else [])
def references(prices):
    for p in POLICIES:
        for name,ids in variants(p):
            yield ('J1recovery',p,name),physical('V4V','ref00',p,prices,ids)
def production(prices):
    for split in ('O','H','F'):
        for t,p in itertools.product(CORE+REF if split=='F' else CORE,POLICIES):
            for label,ids in variants(p) if split=='F' else variants(p)[:1]:
                yield ('J2',split,t,p,label),physical(split,t,p,prices,ids)
    for t in CROSS:
        for recipe,label_ids in itertools.product(('full',)+ABL,variants('PD-SP-LG-PPO')):
            label,ids=label_ids
            yield ('J2a_recipe',t,recipe,label),physical('F',t,'PD-SP-LG-PPO',ids=ids,recipe=recipe)
        for a,p in itertools.product((False,True),repeat=2):
            yield ('J2a_cross',t,str(int(a)),str(int(p))),physical('F',t,'PD-SP-LG-PPO',action=a,priority=p)
    for t,p,enabled in itertools.product(('ref01','ref11'),POLICIES,(False,True)):
        yield ('J2a_cal',t,p,str(int(enabled))),physical('F',t,p,prices,cal=enabled)
    for gap,trays,cap,p in itertools.product((12,8),(2,3,4),((1,1,1),(2,1,1),(1,2,1)),POLICIES):
        t='busy16' if gap==12 else 'overload16'
        yield ('J3',str(gap),str(trays),''.join(map(str,cap)),p),physical('F',t,p,prices,capacity=cap,trays=trays)
    for e,t,i in itertools.product(('MASC','LG-PPO'),CLOUD,range(len(GRID))):
        yield ('J4','F',e,t,str(i)),physical('F',t,'Pooled-SP-'+e,price=GRID[i])
    for split,e,t in itertools.product(('V4V','F'),('MASC','LG-PPO'),CLOUD):
        yield ('J4_PD',split,e,t),physical(split,t,'PD-SP-'+e)
def write_index(path,pairs):
    index=[dict(logical=list(l),key=p.key(),physical=asdict(p)) for l,p in pairs]
    assert len({tuple(i['logical']) for i in index})==len(index)
    dump(path,index)
