import sys; sys.path.insert(0,".")
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, networkx as nx, pandas as pd
eps, n = 0.2, 1

def ymatch(m, mu): return 1.0/(max(m, mu) + 1e-5)
def ub_struct(K, r): return min((eps*K/max(r,1) + np.sqrt(np.log(K)/(2*max(r,1))))**(1/n), 1.0)
def t1_lb(K, Delta):
    brk = eps/Delta - np.sqrt(np.log(K)/(2*K))
    return brk**(1/n) if brk > 0 else 0.0

# ---- builders (bounds only; no MC) ----
def net_parallel(P):
    K = 2*P; y = ymatch(1, 1); katz_sum = P*(2 + y); Delta = 2
    return dict(K=K, Delta=Delta, T2_LB=(eps/katz_sum)**(1/n))

def net_twotier(r, c, mm, seed=0):
    rng = np.random.default_rng(seed); K = r + c
    inp = np.array([rng.choice(r, size=mm, replace=False) for _ in range(c)])
    A = sp.csr_matrix((np.ones(c*mm), (r + np.repeat(np.arange(c), mm), inp.ravel())), shape=(K, K))
    Mtx = sp.csr_matrix((np.ones(c*mm), (np.repeat(np.arange(c), mm), inp.ravel())), shape=(c, r))
    m = int(A.sum(1).max()); mu = int(A.sum(0).max()); y = ymatch(m, mu)
    Delta = int(1 + np.asarray(Mtx.sum(0)).ravel().max())
    beta = spl.spsolve((sp.eye(K) - y*A).tocsc(), np.ones(K))
    return dict(K=K, Delta=Delta, T2_LB=float((eps/beta.sum())**(1/n)))

def net_multitier(w, D, p, seed=0):
    rng0 = np.random.default_rng(seed); K = w*D
    Es = [sp.csr_matrix((rng0.random((w, w)) < p).astype(np.float32)) for _ in range(D-1)]
    rows, cols = [], []
    for d in range(D-1):
        bs, as_ = Es[d].nonzero(); rows.append((d+1)*w + bs); cols.append(d*w + as_)
    A = sp.csr_matrix((np.ones(sum(len(x) for x in rows)),
                       (np.concatenate(rows), np.concatenate(cols))), shape=(K, K))
    m = int(A.sum(1).max()); mu = int(A.sum(0).max()); y = ymatch(m, mu)
    indeg = np.asarray(A.sum(1)).ravel()
    G = nx.from_scipy_sparse_array(A.T, create_using=nx.DiGraph)
    src = np.where(indeg == 0)[0]; samp = src[:min(len(src), 200)]
    Delta = int(max(len(nx.descendants(G, s)) + 1 for s in samp)) if len(samp) else 1
    beta = spl.spsolve((sp.eye(K) - y*A).tocsc(), np.ones(K))
    return dict(K=K, Delta=Delta, T2_LB=float((eps/beta.sum())**(1/n)))

def report(tag, d):
    d = dict(d); d['T1_LB'] = t1_lb(d['K'], d['Delta'])
    d['nonvac'] = d['T1_LB'] > 0; d['T1_beats_T2'] = d['T1_LB'] > d['T2_LB']
    print(f"{tag:22s} K={d['K']:>7} Delta={d['Delta']:>3} "
          f"T1_LB={d['T1_LB']:.4f} T2_LB={d['T2_LB']:.2e} "
          f"nonvac={d['nonvac']!s:>5} T1>T2={d['T1_beats_T2']!s:>5}")
    return d

print("=== Parallel pairs (Delta=2) ===")
for P in [100, 150, 200, 300, 500, 1000, 5000]:
    report('par', net_parallel(P))

print("\n=== MT-sub multitier (mu=pr=0.4, D=50) ===")
for w in [100, 200, 400, 800, 2000]:
    report(f'MT w={w}', net_multitier(w, 50, 0.4/w, seed=2))

print("\n=== Two-tier (fan 3, c=3r) ===")
for r in [1000, 5000, 10000, 20000, 25000, 40000]:
    report(f'2T r={r}', net_twotier(r, 3*r, 3, seed=3))
