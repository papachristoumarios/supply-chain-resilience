import sys; sys.path.insert(0,"."); import numpy as np, pandas as pd, scipy.sparse as sp
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, seaborn as sns
eps, KTOP = 0.2, 6

d = np.load('wiot_subset.npz', allow_pickle=True)
Vmat, country = d['Vmat'], d['country']
K = Vmat.shape[0]
cids = pd.Series(country).astype('category').cat.codes.values          # country id per node
NC = cids.max() + 1

def build_Ain(Vmat, ktop):
    """A_in[i,a]=1 iff a is a top-ktop input supplier of i (column i of Vmat = i's inbound flows)."""
    K = Vmat.shape[0]; rows, cols = [], []
    for i in range(K):
        inflow = Vmat[:, i].copy(); inflow[i] = 0
        top = np.argsort(inflow)[::-1][:ktop]
        top = top[inflow[top] > 0]
        rows += [i]*len(top); cols += list(top)
    return sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(K, K))

Ain = build_Ain(Vmat, KTOP)

def resilience_geo(beta, cids, T=800, seed=0, maxit=40):
    rng = np.random.default_rng(seed); conf = 1 - 1.0/K; best = 0.0
    for x in np.linspace(1e-3, 1.0, 200):
        q = beta*x; xid = x*(1-beta)/(1-beta*x + 1e-12)                 # marginal node failure = x
        Z = rng.random((T, NC)) < q                                     # country-wide shocks
        B = Z[:, cids] | (rng.random((T, K)) < xid)                     # spontaneous failures
        failed = B.copy()
        for _ in range(maxit):                                          # fixed-point cascade (handles I-O cycles)
            new = B | ((Ain @ failed.T.astype(np.float32)).T > 0)
            if new.sum() == failed.sum(): break
            failed = new
        if np.mean(failed.sum(1) <= eps*K) >= conf: best = x
        else: break
    return best

if __name__ == '__main__' and '--test' in sys.argv:
    print('K', K, 'countries', NC, 'mean in-deg', round(np.asarray(Ain.sum(1)).mean(),2))
    import networkx as nx
    G = nx.from_scipy_sparse_array(Ain, create_using=nx.DiGraph)
    print('is DAG?', nx.is_directed_acyclic_graph(G))
    for b in [0.0, 0.5, 1.0]:
        print(f'beta={b}: R={np.mean([resilience_geo(b, cids, seed=s) for s in range(3)]):.3f}')
