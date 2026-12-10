"""Run real queries and structure sweeps. One JSON file per source and tolerance."""
import argparse
from pathlib import Path
import json
import math
import tempfile
from time import perf_counter
import numpy as np
from datasets import real,synthetic,URLS
from ssppr import ROOT,ALPHA

def save(name,record):
    dest=ROOT/'measurements'/name
    dest.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=dest.parent,delete=False) as output:
        json.dump(record,output,indent=1,allow_nan=False)
    Path(output.name).replace(dest)

def measure(fn,truth):
    start=perf_counter()
    result,work=fn()
    return dict(ops=int(work),seconds=perf_counter()-start,max_error=float(np.max(np.abs(result-truth))))

def real_runs(name,count,epsilons,offset=0):
    g=real(name)
    sources=np.random.default_rng(580).choice(g.n,30,replace=False)
    if count>30: raise ValueError('At most 30 sampled sources per graph')
    weights=g.deg
    if g.directed:
        initial=np.diff(g.rev.indptr).astype(float)
        weights=initial.copy()
        for _ in range(110):
            weights=ALPHA*initial+(1-ALPHA)*(g.trans@weights)
    for i,s in enumerate(sources[offset:count],start=offset):
        s=int(s)
        needed=[e for e in epsilons if not (ROOT/'measurements'/f'{name}_{s}_{e}.json').exists()]
        if not needed: continue
        truth,_=g.power(s,1e-10)
        for eps in needed:
            seed=120000+i*100+int(round(-math.log10(eps)))*2
            est,m,c,_=g.approx(s,eps,seed)
            err=float(abs(est-truth).max())
            m.update(max_error=err,missed=int(np.count_nonzero(truth>eps)-np.count_nonzero(truth[c]>eps)))
            row=dict(graph=name,n=g.n,arcs=g.adj.nnz,dmax=int(g.deg.max()),s=s,source_index=i,eps=eps,seed=seed,
                     adaptive=m,bound_scale=float(math.sqrt(truth@weights)/eps))
            if eps==.01:
                _,u,_,_=g.approx(s,eps,seed,True)
                row['uniform']=u
            row['power']=measure(lambda:g.power(s,eps),truth)
            row['forward']=measure(lambda:g.forward(s,eps),truth)
            walks=math.ceil(math.log(2*g.n*g.n)/(2*eps**2))
            row['mc_walk_count']=walks
            if eps>=.001:
                def baseline():
                    hits,steps=g.walks(s,walks,seed+9)
                    return hits/walks,steps
                row['mc']=measure(baseline,truth)
            if name=='facebook' and i==0 and eps==.01:
                _,em,ec,trials=g.approx(s,eps,seed,repeats=2000)
                save('variance.json',dict(s=s,eps=eps,meta=em,candidates=ec.tolist(),truth=truth[ec].tolist(),values=trials.tolist()))
            save(f'{name}_{s}_{eps}.json',row)
            print(name,i,eps,round(err/eps,3),flush=True)

def structure(family,eps):
    for j,param in enumerate({'directed':[2,8,32,128],'regular':[4,16,64,256],'star':[1000,4000,16000,64000,256000]}[family]):
        dest=f'structure_{family}_{param}_{eps}.json'
        if (ROOT/'measurements'/dest).exists(): continue
        n=param if family=='star' else 20000
        g=synthetic(family,n,param,580+j)
        s=int(np.random.default_rng(580+j).integers(1,n))
        est,metrics,_,_=g.approx(s,eps,880+j)
        save(dest,dict(family=family,n=n,parameter=param,arcs=g.adj.nnz,s=s,eps=eps,metrics=metrics))
        print(family,param,eps,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('graph',choices=list(URLS)+['directed','regular','star'])
    p.add_argument('--sources',type=int,default=30)
    p.add_argument('--eps',type=float,nargs='+',default=[.01,.001,.0001])
    p.add_argument('--offset',type=int,default=0)
    a=p.parse_args()
    if a.graph in URLS: real_runs(a.graph,a.sources,a.eps,a.offset)
    else:
        for eps in a.eps: structure(a.graph,eps)
