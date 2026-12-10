import sys; sys.path.insert(0,"."); import numpy as np, networkx as nx, pandas as pd, main as M
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, seaborn as sns
def load(idx):
    df=pd.read_excel('msom-willems.xls',sheet_name=f"{'0' if idx<10 else ''}{idx}_LL")
    G=nx.from_pandas_edgelist(df,'sourceStage','destinationStage',create_using=nx.DiGraph)
    # sheet edges: sourceStage -> destinationStage (supplier -> customer). Transpose to the code
    # convention A[i,j]=1 iff product i requires product j (row i = inputs of i).
    return nx.to_numpy_array(G).astype(float).T
def Rbar(A, eps_grid, T=4000, seed=0):
    rng=np.random.default_rng(seed); K=A.shape[0]; Af=(np.asarray(A)>0)
    G=nx.from_numpy_array(Af.T.astype(int),create_using=nx.DiGraph)
    topo=list(nx.topological_sort(G)); inputs=[np.where(Af[i])[0] for i in range(K)]
    x_grid=np.linspace(0,1,100); conf=1-1.0/K; bestR=np.zeros(len(eps_grid))
    for x in x_grid:
        B=rng.random((T,K))<x; Z=np.ones((T,K),bool)
        for i in topo:
            zi=~B[:,i]; inp=inputs[i]
            if len(inp): zi=zi & Z[:,inp].all(1)
            Z[:,i]=zi
        F=K-Z.sum(1)
        for e,eps in enumerate(eps_grid):
            if np.mean(F<=eps*K)>=conf: bestR[e]=x
    return sum(bestR[k]*(eps_grid[k]-eps_grid[k-1]) for k in range(1,len(eps_grid)))
eps_grid=np.linspace(0,1,20); n=1
ids=[1,3,8,10,13,14,15,20,22,30]
rUB=[]; rLB=[]
for idx in ids:
    A=load(idx); K=A.shape[0]; r=max(int((A.sum(1)==0).sum()),1)
    _,_,info=M.resilience_lb_theorem1(A,0.2,n); reach=info['Delta_actual']
    Rb=Rbar(A,eps_grid)
    UB=K/(2*r); LB=1.0/(2*reach)         # AUC of leading-order bounds eps*K/r and eps/reach
    rUB.append(Rb/UB); rLB.append(Rb/LB)
    print(f"#{idx}: Rbar={Rb:.3f} R/UB={Rb/UB:.3f} R/LB={Rb/LB:.2f}", flush=True)
# figure (seaborn, large fonts)
sns.set_theme()
plt.rc('font', size=M.SMALL_SIZE); plt.rc('axes', titlesize=M.SMALL_SIZE)
plt.rc('axes', labelsize=M.MEDIUM_SIZE); plt.rc('xtick', labelsize=0.8*M.SMALL_SIZE)
plt.rc('ytick', labelsize=M.SMALL_SIZE); plt.rc('legend', fontsize=0.8*M.SMALL_SIZE)
plt.figure(figsize=(M.FIGSIZE,M.FIGSIZE)); xs=np.arange(len(ids)); colors=sns.color_palette()
plt.plot(xs, rUB, 'o-', color=colors[3], label=r'$\bar R_{\mathcal{G}}$ / upper bnd ($\propto K/r$)')
plt.plot(xs, rLB, 's-', color=colors[2], label=r'$\bar R_{\mathcal{G}}$ / lower bnd ($\propto$ reach)')
plt.axhline(1.0, ls='--', color='gray', lw=1)
plt.yscale('log'); plt.xticks(xs, [f'#{i}' for i in ids], rotation=45)
plt.xlabel('Network ID'); plt.ylabel('Resilience / bound'); plt.title('Tightness of Theorem 1 bounds')
plt.legend(); plt.savefig('resilience_bound_ratios.pdf', bbox_inches='tight'); print("saved")
