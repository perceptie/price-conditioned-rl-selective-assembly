import json,sys
from pathlib import Path
import numpy as np,torch
from ariac_cell_sim import CELL
from invariant_belief import arrays,CudaPopulation
from fast_belief import arrays as legacy
def representations():
    torch.set_num_threads(1)
    prop=torch.cuda.get_device_properties(0)
    rng=np.random.default_rng(911);N=512
    state=np.zeros((N,8));state[:,0]=rng.integers(0,4,N)
    state[:,1]=rng.integers(0,9,N);state[:,2]=rng.integers(0,7,N)
    state[:,3:5]=rng.normal(size=(N,2));state[:,5]=rng.uniform(0,.8,N);state[:,6]=rng.uniform(.85,1,N);state[:,7]=1-state[:,6]
    out=[];old=[]
    for B in [8,16,32,64]:
        x,mask,unc,d=arrays(CELL,B,state)
        y,mm,uu,dd=legacy(CELL,B,state)
        assert np.array_equal(mask,mm) and np.array_equal(unc,uu) and np.array_equal(d,dd)
        out.append(x);old.append(y)
    assert all(np.array_equal(out[0],x) for x in out)
    changed=np.flatnonzero(np.any(old[0]!=old[-1],axis=0)).tolist()
    # Compare CPU/CUDA on genuine reachable beliefs; resolve ambiguous exact
    # acceptance on both paths before comparing the eligibility column.
    from invariant_belief import resolve
    torch.manual_seed(941)
    env=CudaPopulation(CELL,32,N);err=0.;different=0
    for i in range(30):
        z=env.z.cpu().numpy().copy();x,m,unc,_=arrays(CELL,32,np.ascontiguousarray(z[:,:8]))
        ix=np.flatnonzero(unc)
        if len(ix):
            mu=z[ix,12:16].copy();n=z[ix,16:20].copy()
            mu[:,-1]=z[ix,3];n[:,-1]=z[ix,2];m[ix,3]=resolve(CELL,mu,n);x[ix,18]=m[ix,3]
        e=env.features()
        err=max(err,float(np.max(np.abs(e['features'].cpu().numpy()-x))))
        different+=int(np.sum(e['mask'].cpu().numpy()!=m))
        dist=torch.rand((N,5),device='cuda');dist[:,4]*=.15
        a=dist.masked_fill(~e['mask'],-1).argmax(1);env.step(a,torch.randn(N,5,device='cuda'))
    assert err<2e-5 and different==0
    return dict(device=prop.name, capability=torch.cuda.get_device_capability(), reachable_states=N*30, max_feature_error=err, mask_discrepancies=different, legacy_B_sensitive_columns=changed)

if __name__=='__main__': Path(sys.argv[1]).write_text(json.dumps(representations(),indent=2))
