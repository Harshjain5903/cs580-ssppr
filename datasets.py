from pathlib import Path
import urllib.request
import numpy as np
from scipy import sparse
from ssppr import Graph,prepare,ROOT

URLS={
 'facebook':'https://raw.githubusercontent.com/benedekrozemberczki/MUSAE/master/input/edges/facebook_edges.csv',
 'dblp':'https://snap.stanford.edu/data/bigdata/communities/com-dblp.ungraph.txt.gz',
 'youtube':'https://snap.stanford.edu/data/bigdata/communities/com-youtube.ungraph.txt.gz',
 'stanford':'https://snap.stanford.edu/data/web-Stanford.txt.gz'}

def real(name):
    folder=ROOT/'data'
    folder.mkdir(exist_ok=True)
    cache=folder/(name+'.npz')
    if not cache.exists():
        raw=folder/(name+('.csv' if name=='facebook' else '.gz'))
        if not raw.exists():
            urllib.request.urlretrieve(URLS[name],raw)
        edges=np.loadtxt(raw,dtype=np.int32,delimiter=',' if name=='facebook' else None,skiprows=int(name=='facebook'))
        labels,ids=np.unique(edges.ravel(),return_inverse=True)
        adj=prepare(ids.reshape(edges.shape),len(labels),name=='stanford')
        sparse.save_npz(cache,adj)
    return Graph(sparse.load_npz(cache),name=='stanford')

def synthetic(family,n,d,seed):
    rng=np.random.default_rng(seed)
    if family=='star':
        u=np.arange(1,n); v=np.zeros(n-1,dtype=int)
    elif family=='directed':
        # Sample distinct ordered non-loop edges uniformly.
        codes=rng.choice(n*(n-1),n*d,replace=False)
        u,v=np.divmod(codes,n-1)
        v+=v>=u
    else:
        # Bipartite regular graph formed by d edge-disjoint cyclic matchings
        # with randomized shifts and independent random labels in both parts.
        half=n//2
        assert n%2==0 and 0<d<=half
        left=rng.permutation(half); right=half+rng.permutation(half)
        shifts=rng.choice(half,d,replace=False)
        u=np.tile(left,d); v=np.concatenate([np.roll(right,int(j)) for j in shifts])
    return Graph(prepare(np.column_stack((u,v)),n,family=='directed'),family=='directed')

if __name__=='__main__':
    for name in URLS:
        g=real(name)
        print(name,g.n,g.adj.nnz,flush=True)
