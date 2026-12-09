"""Common reachable decision states with within-shift uniform reservoir sampling."""
import argparse,gzip,itertools,json,os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from jims_matrix import *
from jims_run_matrix import verify_lock
from cell_jims import Cell,simulate
from policy_registry import Controller,ledger,GAMMA
from shifts import rng_tables
TAGS=('busy8','busy64','overload16','slow','ref11')
LEVELS=[(0,0,0,0.)]+[(*d,s) for d in itertools.product((0,1),repeat=3) if any(d) for s in (.25,.5,1.,1.5,2.)]
def collect(split):
    if split=='F':verify_lock()
    folder=OUT/'fixed_states';folder.mkdir(exist_ok=True)
    dest=folder/(split+'.json.gz')
    if dest.exists():return
    first,n=SPLIT[split];total=[]
    for g,t in enumerate(TAGS):
        ids=list(range(first+g,first+n,5));plants=[Cell(i,t) for i in ids];rng_tables(first,n,plants[0].B)
        seen=dict.fromkeys(ids,0);buffers={i:[] for i in ids};rands={i:np.random.default_rng(np.random.SeedSequence([i,4102])) for i in ids}
        def save(shifts,orders,*unused):
            for plant,o in zip(shifts,orders):
                i=plant.seed;seen[i]+=1;j=seen[i]-1 if seen[i]<=100 else int(rands[i].integers(seen[i]))
                if j>=100:continue
                state={k:getattr(o,k) for k in ('r','h','n','m','fixed_mean','fixed_variance','fixed_product','sum_fail')};state['locked']=list(o.locked)
                row=dict(seed=i,event=seen[i],tag=t,B=plant.B,key=o.key,order=state,PD_price=plant.price())
                if len(buffers[i])<100:buffers[i].append(row)
                else:buffers[i][j]=row
        simulate(plants,Controller('PD-SP-MASC'),save)
        for i in ids:total.extend(sorted(buffers[i],key=lambda v:v['event']))
    tmp=dest.with_suffix('.tmp')
    with gzip.open(tmp,'wt') as f:json.dump(total,f,separators=(',',':'),allow_nan=False)
    tmp.replace(dest)
def evaluate(split):
    if split=='F':verify_lock()
    folder=OUT/'fixed_states'
    with gzip.open(folder/(split+'.json.gz'),'rt') as f:rows=json.load(f)
    outputs=[]
    for name,ids in [('MASC',SEEDS)]+[('LG-PPO',(s,)) for s in SEEDS]+[('LG-PPO',SEEDS)]:
        ctl=Controller('PD-SP-'+name,weights=str(OUT/'weights'),seeds=ids);tree=name=='MASC'
        action=np.empty((len(rows),len(LEVELS)),np.int8);score=np.full((len(rows),len(LEVELS),5),np.nan,np.float32)
        value=np.empty(action.shape,np.float32);valid=np.zeros((len(rows),5),bool)
        root=np.array([r['order']['n']==r['order']['r']==0 for r in rows])
        reread=np.array([r['order']['n']>0 for r in rows])
        for B in sorted({r['B'] for r in rows}):
            selected=np.flatnonzero([r['B']==B for r in rows])
            feat=ledger([SimpleNamespace(**rows[i]['order']) for i in selected],B,tree);mask=feat[4];valid[selected]=mask
            for j,(*direction,scale) in enumerate(LEVELS):
                rho=np.broadcast_to(np.array(direction)*GAMMA*scale,(len(selected),3));q,v=ctl.values(feat,rho,None);q=np.where(mask,q,-np.inf)
                if tree:
                    tie=np.array([3,1,0,2,4]);a=np.where(q.max(1)>0,tie[q[:,tie].argmax(1)],4);v=np.maximum(0,q.max(1))
                else:a=q.argmax(1)
                action[selected,j]=a;score[selected,j]=np.where(mask,q,np.nan);value[selected,j]=v
        label=name+('_'+str(ids[0]) if len(ids)==1 else '_deploy')
        legalread=reread&valid[:,0];base=action[:,0]
        np.savez_compressed(folder/f'{split}_{label}.npz',action=action,legal=valid,legal_action_scores=score,critic_or_surplus=value,root=root,reread_opportunity=legalread)
        for j,level in enumerate(LEVELS):
            for group,select in [('all',np.ones_like(root)),('root',root),('reread',legalread)]:
                m=int(select.sum());a=action[select,j]
                outputs.append(dict(policy=label,direction_scale=level,group=group,states=m,changed=int(sum(a!=base[select])),read=int(sum(a==0)),aborted=int(sum(a==4)),from_read_to_other=int(sum((base[select]==0)&(a!=0))),to_read_from_other=int(sum((base[select]!=0)&(a==0))),value_mean=float(value[select,j].mean()) if m else None))
    dump(folder/(split+'_summary.json'),outputs)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('collect','evaluate'));p.add_argument('split',choices=('S','F'));a=p.parse_args()
    torch.set_num_threads(1);(collect if a.mode=='collect' else evaluate)(a.split)
