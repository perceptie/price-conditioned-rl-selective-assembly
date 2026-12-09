"""Within-bin reconstruction of an accepting interval for the continuous-state refinement."""
import numpy as np
from scipy.special import ndtr

def boundary_terms(q,beta,x,innovation):
    """Each correction moves one snapped boundary to its interpolated position.

    For rows missing the entire positive interval, locally fit the log-concave
    peak to a parabola across three samples. These roots are numerical.
    """
    rows=q.reshape(-1,len(x))
    G=len(x);dx=x[1]-x[0]
    valid=rows>=beta
    found=valid.any(1)
    ids=np.arange(len(rows))
    first=valid.argmax(1)
    last=G-1-valid[:,::-1].argmax(1)
    def cross(j,k):
        y=rows[ids,j];diff=rows[ids,k]-y
        t=np.divide(beta-y,diff,out=np.full_like(y,.5),where=diff!=0)
        return x[j]+np.clip(t,0,1)*(x[k]-x[j])
    terms=[]
    def add(mask,fr,to,idx,sign):
        r=ids[mask]
        if not len(r):return
        a=fr[mask,None];b=to[mask,None]
        # E[1(new window) - 1(snapped window)] at every preceding mean.
        prob=sign*(ndtr((b-x)/innovation)-ndtr((a-x)/innovation))
        terms.append((r,idx[mask],prob))
    old=x[first]-.5*dx
    new=cross(first,np.maximum(0,first-1))
    add(found&(first>0),old,new,np.where(new<old,first-1,first),-1.)
    old=x[last]+.5*dx
    new=cross(last,np.minimum(G-1,last+1))
    add(found&(last<G-1),old,new,np.where(new>old,last+1,last),1.)
    j=np.clip(rows.argmax(1),1,G-2)
    a=(rows[ids,j-1]+rows[ids,j+1]-2*rows[ids,j])*.5
    b=(rows[ids,j+1]-rows[ids,j-1])*.5
    c=rows[ids,j]-beta
    disc=b*b-4*a*c
    den=np.where(a<0,2*a,-1.)
    peak=np.divide(-b,den)
    w=np.sqrt(np.maximum(disc,0))/abs(den)
    missing=(~found)&(a<0)&(disc>0)&(abs(peak)<1)&(w<1)&(rows[ids,j]>beta-.2)
    add(missing,x[j]+(peak-w)*dx,x[j]+(peak+w)*dx,j,1.)
    return terms


def boundary_gains(continuation,terms,beta):
    flat=continuation.reshape(2,-1,continuation.shape[-1])
    reward=np.array([1.,beta])[:,None]
    return [np.maximum(reward-flat[:,row,col],0.) for row,col,_ in terms]


def add_correction(expectation,terms,gains):
    flat=expectation.reshape(2,-1,expectation.shape[-1])
    for (row,_,prob),delta in zip(terms,gains):
        flat[:,row,:]+=delta[:,:,None]*prob
    np.clip(flat,0,1,out=flat)
