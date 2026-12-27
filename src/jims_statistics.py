"""Construct and validate all engineering and inference tables from immutable cell files."""
import csv,gzip,hashlib,itertools,json,os,time
from collections import Counter
from pathlib import Path
import numpy as np
import stats_jims as stats
from jims_matrix import *
from jims_run_matrix import rows,verify_lock
from jims_inference import inference,cloud
from jims_table_io import save_table
def summarize(a,guard=False):
    n=len(a);q,l,arr=[np.array([r[k] for r in a]) for k in ('Q','L','A')]
    assert np.isfinite(q).all() and np.all((q>=0)&(q<=l)&(l<=arr))
    d=a[0]['duration'];scale=d/480;w=stats.weights(n,10000)
    # Multiplications stay in binary64; integer counts are exactly representable.
    qstar=w@q.astype(float);lstar=w@l.astype(float)
    ratio=np.divide(qstar,lstar,out=np.full_like(qstar,np.nan),where=lstar>0)
    valid=ratio[np.isfinite(ratio)]
    data=dict(shifts=n,qualified=int(q.sum()),delivered=int(l.sum()),arrived=int(arr.sum()),Q_per480=q.mean()/scale,
              Q_ci=(np.quantile(qstar,[.025,.975])/n/scale).tolist(),Y=q.sum()/l.sum() if l.sum() else None,Y_ci=np.quantile(valid,[.025,.975]).tolist() if len(valid) else None,
              defect=1-q.sum()/l.sum() if l.sum() else None,Q_per_arrival=q.sum()/arr.sum() if arr.sum() else None,zero_delivery_shifts=int((l==0).sum()),
              shifts_below_target_positive_L=int(((l>0)&(20*q<17*l)).sum()),undefined_Y_bootstraps=len(ratio)-len(valid),
              reads_per_qualified=sum(r['reads'] for r in a)/q.sum() if q.sum() else None,
              total_censored=sum(r['censored_n'] for r in a),censored_age_total=sum(r['censored_age_sum'] for r in a),
              mean_observed_flow=sum(r['delivered_cycle_sum'] for r in a)/l.sum() if l.sum() else None,
              ood_per_decision=sum(r['outside_decisions'] for r in a)/max(1,sum(r['decision_count'] for r in a)))
    for k in ('admitted','aborted','reads','scrapped','in_flight','backlog','decisions','in_cell_wip','system_wip','wip_peak','inspection_util','transfer_util','weld_util','wait_to_admit_mean','wait_to_admit_p50','wait_to_admit_p95','admit_to_weld_mean','admit_to_weld_p50','admit_to_weld_p95','flow_total_p50','flow_total_p95','reference_completed','reference_busy_seconds'):
        v=[r[k] for r in a if r.get(k) is not None];data['mean_shift_'+k]=float(np.mean(v)) if v else None
    data['inspection_slack']=.85-data['mean_shift_inspection_util'];data['transfer_slack']=.98-data['mean_shift_transfer_util']
    for k in ('action_price_mean','time_price_mean','mean_queue'):data[k]=np.mean([r[k] for r in a],axis=0).tolist()
    if a[0].get('recovery'):
        for j in (0,1):
            vals=[r['recovery'][j]['seconds'] for r in a if not r['recovery'][j]['censored']]
            data[f'recovery{j+1}_events']=len(vals);data[f'recovery{j+1}_censored']=n-len(vals);data[f'recovery{j+1}_median_observed']=float(np.median(vals)) if vals else None
    return data
def training(out):
    summary=[]
    for info in sorted((OUT/'training_logs').glob('*.json')):
        record=read(info);r=record['recipe'];s=record['seed'];path=OUT/('warm' if r=='warm' else 'weights')
        extra={}
        if r not in ('warm','lag'):
            with (path/f'{r}_{s}.csv').open() as f:hist=list(csv.DictReader(f))
            assert len(hist)==1800;last=hist[-300:];counts=np.sum([json.loads(i['root_actions']) for i in last],axis=0)
            extra=dict(last300_qualified=sum(float(i['qualified']) for i in last),last300_ended=sum(int(i['ended']) for i in last),last300_aborted=sum(int(i['aborted']) for i in last),last300_fees=sum(float(i['fees']) for i in last),last300_mean_entropy=np.mean([float(i['action_entropy']) for i in last]),last300_root_action_counts=counts.tolist())
        elif r=='lag':
            hist=read(path/f'collector_{s}.json');extra=dict(optimized_decisions=hist['optimized_decisions'],physical_decisions=hist['transitions'],training_shifts=hist['shifts'],workers=hist['workers'],final_duals=[hist['history'][-1][k] for k in ('lambda_I','lambda_T')])
        summary.append({**record,**extra})
    assert len(summary)==50;save_table(out/'training_summary.csv',summary)
def main():
    verify_lock();out=OUT/'tables';out.mkdir(exist_ok=True)
    raw=read(OUT/'evaluation_index.json')
    pp=lambda v:Physical(**{**v,'capacity':tuple(v['capacity']),'ids':tuple(v['ids']),'price':tuple(v['price']) if v['price'] is not None else None})
    index={tuple(z['logical']):pp(z['physical']) for z in raw};pids={p.key():p for p in index.values()}
    assert len(index)==len(raw) and all(x['key']==index[tuple(x['logical'])].key() for x in raw)
    expected={'J2':16*42+2*11*12,'J3':18*12,'J2a_recipe':6*6*4,'J2a_cross':16,'J2a_cal':48,'J4':2*4*2*120,'J4_PD':16,'J1price':2*7*11,'J1recovery':42}
    assert Counter(k[0] for k in index)==Counter(expected)
    compact={};counts={};windows=[];phases=[];bands=[];nrows=0
    for key,p in pids.items():
        a=rows(p);first,n=SPLIT[p.split];assert [r['seed'] for r in a]==list(range(first,first+n))
        for r in a:
            assert all(x<=c for x,c in zip(r['peak_station_occupancy'],p.capacity))
            assert all(0<=r[k]<=1+1e-11 for k in ('inspection_util','transfer_util','weld_util'))
            if p.tag=='campaign':assert sum(w['window']['Q'] for w in r['windows'])==r['Q'] and len(r['windows'])==3
        compact[key]=summarize(a)
        counts[key]=np.asarray([[r['Q'],r['L']] for r in a],dtype=np.int64);nrows+=len(a)
        if p.tag=='campaign':
            for j in range(3):
                w=[z['windows'][j]['window'] for z in a];q=sum(z['Q'] for z in w);l=sum(z['L'] for z in w)
                windows.append(dict(physical_key=key,window=j+1,Q=q/n,L=l,A=sum(z['A'] for z in w),Y=q/l if l else None,in_cell_wip=np.mean([z['in_cell_wip'] for z in w]),system_wip=np.mean([z['system_wip'] for z in w]),util=np.mean([z['util'] for z in w],axis=0).tolist(),right_censored=sum(z['censored'] for z in w)))
        if a[0].get('phase160_QLAR'):
            ar=np.asarray([z['phase160_QLAR'] for z in a]);m=ar.sum(0)
            for j,(q,l,arr,rd) in enumerate(m):phases.append(dict(physical_key=key,interval_start=160*j,interval_end=160*(j+1),Q=q,L=l,A=arr,reads=rd,Y=q/l if l else None))
        if a[0].get('price20') and p.control.startswith('PD-') and tuple(p.ids)==tuple(SEEDS):
            z=np.asarray([r['price20'] for r in a]);w=stats.weights(n,10000).astype(float);boot=(w@z.reshape(n,-1)/n).reshape(-1,*z.shape[1:]);ci=np.quantile(boot,[.025,.975],axis=0)
            for j,k in itertools.product(range(z.shape[1]),range(3)):bands.append(dict(physical_key=key,start=20*j,station=k,mean=z[:,j,k].mean(),pointwise_lo=ci[0,j,k],pointwise_hi=ci[1,j,k],zero_bin_fraction=np.mean(z[:,j,k]==0)))
    from cell import CASES
    tables=[]
    for k,p in index.items():
        phase=k[0]
        controller=k[3] if phase=='J2' else k[4] if phase=='J3' else k[2] if phase=='J2a_cal' else k[1] if phase=='J1recovery' else p.control
        cfg=CASES.get('busy_inf' if p.tag=='busy64' else p.tag)
        tables.append(dict(logical=k,physical_key=p.key(),phase=phase,split=p.split,tag=p.tag,policy=controller,
                           fit_seeds=p.ids,fit_label=str(p.ids[0]) if len(p.ids)==1 else 'deploy',recipe=p.recipe,
                           action_price_enabled=p.action,priority_price_enabled=p.priority,reference_calibration=p.cal,
                           static_station_price=p.price,capacity=p.capacity,trays=p.trays,read_budget=cfg[2] if cfg else 32,
                           horizon_seconds=1440 if p.tag=='campaign' else 480,nominal_gap_seconds=cfg[1] if cfg else 12,
                           **compact[p.key()]))
    save_table(out/'all_engineering_cells.csv.gz',tables)
    for tag,name in [('J2','closed_loop'),('J3','capacity'),('J2a_cal','calibration'),('J2a_recipe','ablation'),('J2a_cross','action_priority')]:save_table(out/(name+'.csv'),[r for r in tables if r['phase']==tag])
    save_table(out/'campaign_windows.csv',windows);save_table(out/'disturbance_intervals.csv.gz',phases);save_table(out/'price_bands.csv.gz',bands)
    inference(index,counts,out);cloud(index,out);training(out)
    dump(out/'completeness.json',dict(logical_cells=len(index),physical_cells=len(pids),unique_shift_rows=nrows,logical_shift_rows=sum(SPLIT[p.split][1] for p in index.values()),phase_cells=expected,missing_cells=0,nonfinite_required_counts=0,conservation_violations=0,occupancy_violations=0,homogeneous_frozen_anchors=read(OUT/'anchors/anchor_parity.json')))
if __name__=='__main__':main()
