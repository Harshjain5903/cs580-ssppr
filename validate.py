"""Independent checks with analytic PPR and direct linear algebra."""
import numpy as np
from ssppr import Graph,prepare,ALPHA

def check(edges,n,directed):
    g=Graph(prepare(np.array(edges),n,directed),directed)
    transition=g.adj.toarray()/g.deg[:,None]
    reference=np.linalg.solve(np.eye(n)-(1-ALPHA)*transition.T,ALPHA*np.eye(n))
    for s in range(n):
        truth,ops=g.power(s,1e-12)
        np.testing.assert_allclose(truth,reference[:,s],rtol=0,atol=1.1e-12)
        for eps in [.03,.003]:
            for uniform in [False,True]:
                estimate,m,targets,_=g.approx(s,eps,17,uniform)
                assert max(abs(estimate-reference[:,s]))<=eps
                assert set(np.flatnonzero(reference[:,s]>eps))<=set(targets)
            f,_=g.forward(s,eps)
            assert max(abs(f-reference[:,s]))<=eps
    return g

if __name__=='__main__':
    check([(0,1),(1,2),(2,0)],3,True)
    check([(0,1),(0,1),(1,2),(0,2),(2,2)],4,True)
    star=check([(0,i) for i in range(1,9)],9,False)
    truth,_=star.power(0,1e-13)
    np.testing.assert_allclose(truth[0],1/(2-ALPHA))
    np.testing.assert_allclose(truth[1:],(1-ALPHA)/(8*(2-ALPHA)))
    print('Direct solve checks passed for all sources on a directed cycle, a graph with sinks and an isolate, and a star.')
