import sys; sys.path.insert(0, ".")
import numpy as np, networkx as nx, main as M

# ---- fast MC resilience (matches estimate_resilience for y=1, rho=0, constant n) ----
def ancestors_matrix(A):
    # A[i,j]=1 iff i requires j (j is an input/ancestor of i). Reachability of ancestors.
    G = nx.from_numpy_array((np.asarray(A).T > 0).astype(int), create_using=nx.DiGraph)  # flow j->i
    anc = [np.array(sorted(nx.ancestors(G, i) | {i}), dtype=int) for i in range(A.shape[0])]
    return anc

def mc_resilience_fast(A, n, eps, T=4000, grid=None, seed=0):
    rng = np.random.default_rng(seed); K = A.shape[0]
    anc = ancestors_matrix(A)
    if grid is None: grid = np.linspace(1e-4, 1.0, 200)
    conf = 1 - 1.0/K; best = 0.0
    for x in grid:
        u = x**n
        B = rng.random((T, K)) < u
        F = np.zeros(T, dtype=int)
        for i in range(K):
            F += B[:, anc[i]].any(1)
        if np.mean(F <= eps*K) >= conf: best = x
        else: break
    return best

# ---- cross-validate against the repo's estimate_resilience on a small net ----
def two_tier(r,c,m,seed=0):
    rng=np.random.default_rng(seed); K=r+c; A=np.zeros((K,K))
    for j in range(c):
        for i in rng.choice(r,size=min(m,r),replace=False): A[r+j,i]=1
    return A

A = two_tier(5, 35, 2)
fast = mc_resilience_fast(A, 1, 0.2, T=6000)
repo = M.estimate_resilience(A, '1', 0.2, 6000)
print(f"CROSS-VALIDATION (two-tier K=40): fast_MC={fast:.3f}  repo_MC={repo:.3f}  (should match)")

# ---- direct validation: survival probability P[S >= (1-eps)K] at fixed x ----
def surv_prob_fast(A, n, eps, x, T=8000, seed=0):
    rng=np.random.default_rng(seed); K=A.shape[0]; anc=ancestors_matrix(A); u=x**n
    B = rng.random((T,K)) < u
    F = np.zeros(T,dtype=int)
    for i in range(K): F += B[:,anc[i]].any(1)
    return np.mean(F <= eps*K)

def parallel_pairs(P):   # P raws, P finals, each final requires its own raw -> reach=2, resilient
    K=2*P; A=np.zeros((K,K))
    for j in range(P): A[P+j, j]=1
    return A

Apar = parallel_pairs(40)   # K=80, low reach
print("\nDirect validation P[S>=(1-eps)K] (parallel pairs K=80, eps=0.2, n=1):")
for x in [0.05, 0.10, 0.20, 0.30]:
    pf = surv_prob_fast(Apar, 1, 0.2, x, T=8000)
    pr,_ = M.estimate(Apar, '1', 0.2, 8000, x, [], mode='survival_probability')
    print(f"  x={x:.2f}:  fast={pf:.3f}   repo={pr:.3f}")

# ============================ FULL R2-2 PANEL ============================
import pandas as pd
def path(K):
    A=np.zeros((K,K));  [A.__setitem__((i,i-1),1) for i in range(1,K)]; return A
def multitier(w,D,p,seed=0):
    rng=np.random.default_rng(seed); K=w*D; A=np.zeros((K,K))
    for d in range(D-1):
        for a in range(w):
            for b in range(w):
                if rng.random()<p: A[(d+1)*w+b, d*w+a]=1
    return A
def er_dag(K,p,seed=0):       # random DAG: edge i->j (i<j) wp p, j requires i
    rng=np.random.default_rng(seed); A=np.zeros((K,K))
    for j in range(K):
        for i in range(j):
            if rng.random()<p: A[j,i]=1
    return A
def katz_lb(A,eps,n):
    K=A.shape[0]; mu=A.sum(0).max(); y=0.99/mu if mu>0 else 0.99
    beta=np.linalg.inv(np.eye(K)-y*A).sum(-1); return (eps/beta.sum())**(1/int(n)), y

def load_willems(idx):
    df=pd.read_excel('msom-willems.xls', sheet_name=f"{'0' if idx<10 else ''}{idx}_LL")
    G=nx.from_pandas_edgelist(df,'sourceStage','destinationStage',create_using=nx.DiGraph)
    # sheet edges: sourceStage -> destinationStage (supplier -> customer). Transpose to the code
    # convention A[i,j]=1 iff product i requires product j (row i = inputs of i).
    return nx.to_numpy_array(G).astype(float).T

eps,n=0.2,1
panel=[('Parallel pairs',parallel_pairs(50)),
       ('Two-tier (bounded $\\mu$)',two_tier(20,80,2,seed=3)),
       ('Path (serial line)',path(120)),
       ('Multi-tier subcritical',multitier(4,30,0.2,seed=2)),
       ('Multi-tier supercritical',multitier(20,6,0.35,seed=2)),
       ('Random DAG ($p{=}0.05$)',er_dag(120,0.05,seed=1))]
for idx in [1,2,3]:
    try: panel.append((f'Willems \\#{idx}', load_willems(idx)))
    except Exception as e: print('willems load fail',idx,e)

rows=[]
for name,A in panel:
    K=A.shape[0]
    lbp,lbr,info=M.resilience_lb_theorem1(A,eps,n)
    isdag=info['is_dag']; Da=info.get('Delta_actual'); Dp=info.get('Delta')
    corr=np.sqrt(np.log(K)/(2*K))
    t1reach_main = (eps/Da)**(1/n) if (isdag and Da) else np.nan
    t1param_main = (eps/Dp)**(1/n) if (isdag and Dp) else np.nan
    t1full = lbr if lbr is not None else np.nan
    t2,_=katz_lb(A,eps,n)
    ub,_=M.resilience_ub(A,eps,1,n)
    mc=mc_resilience_fast(A,n,eps,T=6000)
    rows.append(dict(net=name,K=K,mu=info['mu'],D=info['D'],c=info['c'],Da=Da,
                     MC=mc,T2=t2,T1reach=t1reach_main,T1param=t1param_main,T1full=t1full,UB=min(ub,1.0)))
df=pd.DataFrame(rows)
pd.set_option('display.width',200,'display.float_format',lambda v:f'{v:.3f}')
print("\n================ R2-2 COMPARISON (eps=0.2, n=1) ================")
print(df[['net','K','mu','D','Da','MC','T2','T1reach','T1param','UB']].to_string(index=False))
df.to_csv('r2_tightness_results.csv',index=False)
