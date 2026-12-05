import numpy as np
def ssr(response, anchors, epsilon=0., temperature=1.):
    a=np.asarray(anchors,float); r=np.asarray(response,float)
    s=(a@r)/np.maximum(np.linalg.norm(a,axis=-1)*np.linalg.norm(r),1e-12)
    w=s-s.min(axis=-1,keepdims=True)
    w[np.arange(len(w)),s.argmin(axis=-1)]+=epsilon
    w=w**(1/temperature); totals=w.sum(axis=-1,keepdims=True)
    return np.divide(w,totals,out=np.full_like(w,.2),where=totals>0).mean(axis=0)
def ks(a,b): return float(1-np.max(np.abs(np.cumsum(a)-np.cumsum(b))))
def corr(a,b):
    return float(np.corrcoef(a,b)[0,1]) if len(a)>=3 and np.std(a)>0 and np.std(b)>0 else np.nan
def benchmark(human, synthetic, repeats=2000, seed=42):
    rng=np.random.default_rng(seed); ids=sorted(set(human)&set(synthetic)); xx=[];xy=[]
    if len(ids)<3: raise ValueError('At least three matched surveys required')
    for _ in range(repeats):
        a=[];b=[];c=[]
        for k in ids:
            h=rng.permutation(human[k]); n=min(len(h)//2,len(synthetic[k]))
            if n<2: raise ValueError('Insufficient matched respondents')
            a.append(h[:n].mean());b.append(h[n:2*n].mean());c.append(rng.choice(synthetic[k],n,replace=False).mean())
        xx.append(corr(a,b));xy.append(corr(a,c))
    x=np.nanmean(xx);y=np.nanmean(xy)
    return dict(human_split_half=x,synthetic_human=y,attainment=y/x if x>0 else np.nan)
