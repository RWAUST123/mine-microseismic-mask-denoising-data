"""STA/LTA and local AIC on finite, nonzero traces at 1024 Hz."""
import numpy as np, itertools
eps=np.finfo(float).eps
pairs=[(200,50),(100,50),(60,30),(40,40),(30,20),(20,20),(15,30),(10,15),(25,60),(50,100),(100,150)]
grid=list(itertools.product([5,10,20,30],[100,200],[2,3,4],[0,.02,.05,.1,.2,.3],pairs))
grid=[(s,l,h,r,b,a) for s,l,h,r,(b,a) in grid if l/s>h]
old=grid.index((20,200,3,0,200,50))
def ns(t):return round(t*1.024)
def coarse(x,sta,lta,h,f):
    c=np.pad(np.cumsum(x*x,axis=1),((0,0),(1,0)))
    def energy(n):return np.pad((c[:,n:]-c[:,:-n])/n,((0,0),(n-1,0)))
    u=energy(ns(sta));v=energy(ns(lta))
    ratio=u/np.maximum(v,np.maximum(eps,f*f*u.max(1,keepdims=True)))
    ratio[:,:ns(lta)]=0
    return ratio
def trigger(q,h):
    peak=q.argmax(1);rows=np.arange(len(q))
    mask=q<h
    t=peak-np.argmax(mask[rows[:,None],peak[:,None]-np.arange(q.shape[1])],1)+1
    return np.where(q[rows,peak]>=h,t,-1)
def refine(x,t,b,a):
    l=np.maximum(0,t-ns(b));end=np.minimum(x.shape[1],t+ns(a))
    n=(end-l)[:,None]
    j=np.arange(0,ns(b)+ns(a))
    z=x[np.arange(len(t))[:,None],np.minimum(l[:,None]+j,x.shape[1]-1)]
    c=np.pad(z.cumsum(1),((0,0),(1,0)));d=np.pad((z*z).cumsum(1),((0,0),(1,0)))
    y=np.arange(len(t))[:,None]
    p=np.maximum(j,1);m=np.maximum(n-j,1)
    cost=p*np.log(np.maximum(eps,d[:,j]/p-(c[:,j]/p)**2))+m*np.log(np.maximum(eps,(d[y,n]-d[:,j])/m-((c[y,n]-c[:,j])/m)**2))
    cost=np.where((j>=5)&(j<n-5),cost,np.inf)
    return np.where(t<0,-1,l+cost.argmin(1)),l,end
def predict(x,params):
    x=x/abs(x).max(1,keepdims=True)
    prev=None
    for s,l,h,f,b,a in params:
        if prev!=(s,l,h,f):
            q=coarse(x,s,l,h,f);t=trigger(q,h);prev=s,l,h,f
        p,left,end=refine(x,t,b,a)
        yield np.stack([t,p,left,end],1)

def pick_ms(x):
    """Input [traces,samples]. Return milliseconds or NaN for a missed trigger."""
    x=np.asarray(x,dtype=float)
    if x.ndim!=2 or x.shape[1]<256 or not np.isfinite(x).all() or (np.abs(x).max(1)==0).any():
        raise ValueError("Expected nonzero finite traces, at least 256 samples each")
    result=next(predict(x,[(30,100,2,.05,100,150)]))
    return np.where(result[:,1]<0,np.nan,result[:,1]/1.024)

if __name__=="__main__":
    from pathlib import Path
    d=np.load(Path(__file__).resolve().parents[1]/"examples"/"example.npz")
    print("Synthetic demonstration only",pick_ms(d["input"]),pick_ms(d["proposed"]))
