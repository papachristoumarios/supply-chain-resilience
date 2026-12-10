import sys; sys.path.insert(0,"."); import numpy as np, networkx as nx, pandas as pd, main as M
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from r2_yaware import mc_resilience_y

# ---------- generators (A[i,j]=1 iff i requires j) ----------
def parallel_pairs(P):
    K=2*P;A=np.zeros((K,K)); [A.__setitem__((P+j,j),1) for j in range(P)]; return A
def two_tier(r,c,m,s=0):
    rng=np.random.default_rng(s);K=r+c;A=np.zeros((K,K))
    for j in range(c):
        for i in rng.choice(r,min(m,r),replace=False):A[r+j,i]=1
    return A
def path(K):
    A=np.zeros((K,K)); [A.__setitem__((i,i-1),1) for i in range(1,K)]; return A
def multitier(w,D,p,s=0):
    rng=np.random.default_rng(s);K=w*D;A=np.zeros((K,K))
    for d in range(D-1):
        for a in range(w):
            for b in range(w):
                if rng.random()<p:A[(d+1)*w+b,d*w+a]=1
    return A
def er_dag(K,p,s=0):
    rng=np.random.default_rng(s);A=np.zeros((K,K))
    for j in range(K):
        for i in range(j):
            if rng.random()<p:A[j,i]=1
    return A
def load_willems(idx):
    df=pd.read_excel('msom-willems.xls',sheet_name=f"{'0' if idx<10 else ''}{idx}_LL")
    G=nx.from_pandas_edgelist(df,'sourceStage','destinationStage',create_using=nx.DiGraph)
    # sheet edges: sourceStage -> destinationStage (supplier -> customer). Transpose to the code
    # convention A[i,j]=1 iff product i requires product j (row i = inputs of i).
    return nx.to_numpy_array(G).astype(float).T
def katz_lb(A,eps,n,y):
    K=A.shape[0]; beta=np.linalg.inv(np.eye(K)-y*A).sum(-1); return (eps/beta.sum())**(1/n)

eps,n=0.2,1
panel=[('Parallel pairs',parallel_pairs(1000)),('Two-tier (bounded $\\mu$)',two_tier(30,90,2,3)),
       ('Path (serial line)',path(140)),('Multi-tier subcritical',multitier(5,28,0.15,2)),
       ('Multi-tier supercritical',multitier(24,6,0.3,2)),('Random DAG',er_dag(140,0.04,1))]
for idx in [1,3,5]: panel.append((f'Willems \\#{idx}',load_willems(idx)))

rows=[]
for name,A in panel:
    K=A.shape[0]; lbp,lbr,info=M.resilience_lb_theorem1(A,eps,n)
    mu=info['mu']; ystar=0.99/mu if mu>0 else 0.99
    mc1=mc_resilience_y(A,n,eps,y=1.0,T=6000)
    mcy=mc_resilience_y(A,n,eps,y=ystar,T=6000)
    t1lb=lbr if lbr is not None else np.nan          # Thm1 LB (full, with slack), y=1
    t1ub,_=M.resilience_ub(A,eps,1,n); t1ub=min(t1ub,1.0)
    t2=katz_lb(A,eps,n,ystar)                         # Thm2 Katz LB, y=ystar
    rows.append(dict(Network=name,K=K,mu=mu,D=info['D'],c=info['c'],Delta=info['Delta_actual'],
        MC1=mc1,T1_LB=t1lb,T1_UB=t1ub,ystar=ystar,MCy=mcy,T2_LB=t2))
df=pd.DataFrame(rows); df.to_csv('r2_tightness_results.csv',index=False)
pd.set_option('display.width',220)
print("=== R2-2 PANEL (eps=0.2, n=1).  y=1 cols: physical (Thm1).  y* cols: decoupled (Thm2) ===")
print(df.round(3).to_string(index=False))

# ---------- convergence figure: Thm1 LB -> MC as K grows (parallel pairs, fixed Delta=2) ----------
Ks=[60,150,400,1000,2500]; mc=[]; t1=[]; main=[]
for P in [k//2 for k in Ks]:
    A=parallel_pairs(P); K=2*P
    mc.append(mc_resilience_y(A,n,eps,y=1.0,T=3000))
    _,lbr,_=M.resilience_lb_theorem1(A,eps,n); t1.append(lbr)
    main.append((eps/2)**(1/n))     # asymptotic main term (Delta=2)
# match the main-paper style: seaborn theme (as in correlations.ipynb) + large fonts
import seaborn as sns
sns.set_theme()  # seaborn gray-grid theme + palette
plt.rc('font', size=M.SMALL_SIZE); plt.rc('axes', titlesize=M.SMALL_SIZE)
plt.rc('axes', labelsize=M.MEDIUM_SIZE); plt.rc('xtick', labelsize=M.SMALL_SIZE)
plt.rc('ytick', labelsize=M.SMALL_SIZE); plt.rc('legend', fontsize=M.SMALL_SIZE)
plt.rc('figure', titlesize=M.BIGGER_SIZE)
plt.figure(figsize=(M.FIGSIZE, M.FIGSIZE))
plt.plot(Ks, mc, marker='o', label=r'$\hat R_G(\varepsilon)$ (Monte Carlo)')
plt.plot(Ks, t1, marker='s', label=r'Theorem 1 lower bound')
plt.axhline((eps/2)**(1/n), ls=':', color='gray', label=r'$(\varepsilon/\Delta)^{1/n}$')
plt.xscale('log')
plt.xlabel('Number of products $K$')
plt.ylabel(r'$R_G(\varepsilon)$')
plt.title(r'Parallel pairs ($\Delta=2$)')
plt.legend()
plt.savefig('resilience_theorem1_convergence.pdf', bbox_inches='tight')
print("\nsaved resilience_theorem1_convergence.pdf")
print("convergence K:",Ks,"\n MC:",[round(v,3) for v in mc],"\n T1:",[round(v,3) for v in t1])
