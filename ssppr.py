"""Sparse graph preparation, SSPPR estimators and measured operation counters."""
import ctypes as ct
import math
import time
from pathlib import Path
import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent
lib = ct.CDLL(str(ROOT / 'kernels.so'))
I, D, L, U = ct.c_int, ct.c_double, ct.c_int64, ct.c_uint
def array(dtype):
    return np.ctypeslib.ndpointer(dtype, flags='C_CONTIGUOUS')
indices, doubles, counters = map(array,[np.int32,np.float64,np.int64])
lib.monte.argtypes = [I,D,L,U,indices,indices,counters]
lib.monte.restype = L
lib.forward.argtypes = [I,I,D,D,indices,indices,doubles]
lib.forward.restype = L
lib.solve.argtypes = [I,I,D,D,indices,indices,indices,indices,indices,doubles,I,I,I,I,U,doubles,counters]
lib.solve.restype = None
ALPHA=.2

def prepare(edges, n, directed):
    u,v=edges.T
    keep=u!=v
    u,v=u[keep],v[keep]
    if not directed:
        u,v=np.r_[u,v],np.r_[v,u]
    adj=sparse.csr_matrix((np.ones(len(u),dtype=np.float64),(u,v)),shape=(n,n))
    adj.data.fill(1)
    dead=np.flatnonzero(np.diff(adj.indptr)==0)
    if len(dead):
        adj+=sparse.csr_matrix((np.ones(len(dead)),(dead,dead)),shape=adj.shape)
    adj.sort_indices()
    return adj

class Graph:
    def __init__(self, adj, directed):
        self.adj=adj
        self.n=adj.shape[0]
        self.deg=np.diff(adj.indptr)
        self.directed=directed
        self.rev=adj.T.tocsr()
        self.trans=self.rev.copy()
        self.trans.data /= self.deg[self.trans.indices]

    def power(self, s, tolerance):
        # Omitted tail mass after k terms is (1-alpha)^k.
        terms=math.ceil(math.log(tolerance)/math.log1p(-ALPHA))
        mass=np.zeros(self.n)
        mass[s]=ALPHA
        score=mass.copy()
        for _ in range(1,terms):
            mass=(1-ALPHA)*(self.trans@mass)
            score+=mass
        return score,(terms-1)*self.adj.nnz

    def walks(self,s,count,seed):
        hits=np.zeros(self.n,dtype=np.int64)
        steps=lib.monte(s,ALPHA,count,seed,self.adj.indptr,self.adj.indices,hits)
        return hits,steps

    def approx(self,s,eps,seed,uniform=False,repeats=None):
        start=time.perf_counter()
        n=self.n
        walks=math.ceil(12*math.log(2*n**3)/eps)
        hits,steps=self.walks(s,walks,seed)
        c=np.flatnonzero(hits>eps*walks/2).astype(np.int32)
        rough=hits[c]/walks
        nt=math.ceil(18*math.log(2*n*n))
        trials=np.empty((repeats or nt,len(c)))
        stats=np.zeros(5,dtype=np.int64)
        lib.solve(n,s,ALPHA,eps,self.adj.indptr,self.adj.indices,self.rev.indptr,
                  self.rev.indices,c,rough,len(c),nt,len(trials),uniform,seed+1,trials,stats)
        estimate=np.zeros(n)
        estimate[c]=np.median(trials,axis=0)
        metrics=dict(phase1_walks=walks,phase1_steps=steps,trial_push_edges=int(stats[0]),
                     final_push_edges=int(stats[1]),residue_lookups=int(stats[2]),
                     phase3_steps=int(stats[3]),walks_per_trial=int(stats[4]),
                     candidates=len(c),trials=len(trials),ops=int(steps+stats[:4].sum()),
                     seconds=time.perf_counter()-start)
        return estimate,metrics,c,trials

    def forward(self,s,eps):
        out=np.zeros(self.n)
        scale=self.adj.nnz if self.directed else self.deg.max()
        work=lib.forward(self.n,s,ALPHA,eps/scale,self.adj.indptr,self.adj.indices,out)
        return out,work
