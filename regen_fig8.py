import sys; sys.path.insert(0,"."); import numpy as np, networkx as nx, pandas as pd, main as M
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, seaborn as sns

def Rcurve(A, eps_grid, T=4000, x_grid=None, seed=0):
    rng=np.random.default_rng(seed); K=A.shape[0]; Af=(np.asarray(A)>0)
    G=nx.from_numpy_array(Af.T.astype(int),create_using=nx.DiGraph)
    topo=list(nx.topological_sort(G)); inputs=[np.where(Af[i])[0] for i in range(K)]
    if x_grid is None: x_grid=np.linspace(0,1,100)
    conf=1-1.0/K; bestR=np.zeros(len(eps_grid))
    for x in x_grid:
        B=rng.random((T,K))<x; Z=np.ones((T,K),bool)
        for i in topo:                 # y=1: product up iff not spont-down and all inputs up
            zi=~B[:,i]; inp=inputs[i]
            if len(inp): zi=zi & Z[:,inp].all(1)
            Z[:,i]=zi
        F=K-Z.sum(1)
        for e,eps in enumerate(eps_grid):
            if np.mean(F<=eps*K)>=conf: bestR[e]=x
    return bestR
def load(idx):
    df=pd.read_excel('msom-willems.xls',sheet_name=f"{'0' if idx<10 else ''}{idx}_LL")
    G=nx.from_pandas_edgelist(df,'sourceStage','destinationStage',create_using=nx.DiGraph)
    # sheet edges: sourceStage -> destinationStage (supplier -> customer). Transpose to the code
    # convention A[i,j]=1 iff product i requires product j (row i = inputs of i).
    return nx.to_numpy_array(G).astype(float).T
def tiers(idx):
    sd=pd.read_excel('msom-willems.xls',sheet_name=f"{'0' if idx<10 else ''}{idx}_SD")
    vals,counts=np.unique(sd['relDepth'],return_counts=True)
    return 1+vals.astype(int), counts

ids=[10,20,30]; A={i:load(i) for i in ids}
eps=np.linspace(0,1,20)
auc={}; curves={}
for i in ids:
    R=Rcurve(A[i],eps,T=4000,seed=0); curves[i]=R
    auc[i]=sum(R[k]*(eps[k]-eps[k-1]) for k in range(1,len(eps)))
    print(f"#{i}: K={A[i].shape[0]:4d}  AUC(R_G)={auc[i]:.3f}", flush=True)

# ---- shared style (matches the new figures) ----
def style():
    sns.set_theme()
    plt.rc('font', size=M.SMALL_SIZE); plt.rc('axes', titlesize=24)
    plt.rc('axes', labelsize=28); plt.rc('xtick', labelsize=M.SMALL_SIZE)
    plt.rc('ytick', labelsize=M.SMALL_SIZE); plt.rc('legend', fontsize=0.8*M.SMALL_SIZE)

# Panel (b): R vs eps
style(); plt.figure(figsize=(M.FIGSIZE,M.FIGSIZE)); colors=sns.color_palette()
for k,i in enumerate(ids):
    plt.plot(eps, curves[i], marker='o', ms=4, color=colors[k], label=f'Network #{i} (AUC: {auc[i]:.3f})')
plt.xlabel(r'Tolerance $\varepsilon$'); plt.ylabel(r'$\hat R_G(\varepsilon)$')
plt.title('Effect of tolerance'); plt.ylim(bottom=0); plt.legend()
plt.savefig('resilience_monte_carlo_vs_eps_msom_willems.pdf', bbox_inches='tight'); print("saved panel (b)")

# Panel (a): tier distribution
style(); plt.figure(figsize=(M.FIGSIZE,M.FIGSIZE)); colors=sns.color_palette(); mx=0
for k,i in enumerate(ids):
    v,c=tiers(i); mx=max(mx,v.max())
    plt.bar(v+0.25*k, c, 0.25, color=colors[k], label=f'Network #{i}')
plt.xticks(np.arange(1,mx+1)); plt.xlim(0.5, mx+0.8)
plt.xlabel('Tier'); plt.ylabel('Number of nodes'); plt.title('Tier distribution'); plt.legend()
plt.savefig('statistics.pdf', bbox_inches='tight'); print("saved panel (a)")
