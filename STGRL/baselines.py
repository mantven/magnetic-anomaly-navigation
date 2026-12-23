"""Classical reference matchers. No positions from the query run are used."""
import numpy as np

def standard(x):
    return (x-x.mean(1,keepdims=True))/np.maximum(x.std(1,keepdims=True),1e-6)

def correlation(x, bank):
    a=standard(x).reshape(len(x),-1)
    b=standard(bank).reshape(len(bank),-1)
    return (a@b.T)/a.shape[1]

def dtw(x,bank,sim):
    # Scalar DTW, constrained to +/- 3 seconds, top 32 by scalar correlation.
    a=standard(x[:,:,3].reshape(len(x),20,2).mean(-1))
    b=standard(bank[:,:,3].reshape(len(bank),20,2).mean(-1))
    short=np.argpartition(-sim,31,axis=1)[:,:32]
    out=[]
    for start in range(0,len(a),256):
        idx=short[start:start+256]
        q=a[start:start+256]
        refs=b[idx]
        prev=np.full((21,len(q),32),np.inf,dtype='f')
        prev[0]=0
        for i in range(1,21):
            cur=np.full_like(prev,np.inf)
            for j in range(max(1,i-3),min(21,i+4)):
                cur[j]=(q[:,i-1,None]-refs[:,:,j-1])**2+np.minimum(
                    np.minimum(prev[j],prev[j-1]),cur[j-1])
            prev=cur
        out.append(idx[np.arange(len(idx)),prev[-1].argmin(1)])
    return np.concatenate(out)

def particles(sim,lengths,n=4096,seed=42):
    """Discrete route-index bootstrap PF. Uniform initial prior and recovery."""
    rng=np.random.default_rng(seed)
    limits=np.repeat(np.cumsum(lengths),lengths)
    m=sim.shape[1]
    ids=rng.integers(m,size=n)
    estimates=[]
    for t,scores in enumerate(sim):
        if t:
            nxt=ids+rng.choice([0,1,2],n,p=[.15,.7,.15])
            reset=(nxt>=limits[ids])|(rng.random(n)<.02)
            nxt[reset]=rng.integers(m,size=reset.sum())
            ids=nxt
        w=np.exp(1.5*scores[ids].astype(float))
        w/=w.sum()
        estimates.append(np.bincount(ids,weights=w,minlength=m).argmax())
        cdf=w.cumsum()
        cdf[-1]=1.
        ids=ids[np.searchsorted(cdf,(np.arange(n)+rng.random())/n)]
    return np.array(estimates)
