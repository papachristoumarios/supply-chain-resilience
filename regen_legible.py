import sys; sys.path.insert(0,"."); import numpy as np, networkx as nx, pandas as pd, main as M
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, seaborn as sns
from r2_yaware import mc_resilience_y

def big():
    sns.set_theme()
    plt.rc('font', size=19); plt.rc('axes', titlesize=21)
    plt.rc('axes', labelsize=25); plt.rc('xtick', labelsize=19)
    plt.rc('ytick', labelsize=19); plt.rc('legend', fontsize=17)
    plt.rc('lines', markersize=7, linewidth=2.2)
FS=M.FIGSIZE
def load(idx):
    df=pd.read_excel('msom-willems.xls',sheet_name=f"{'0' if idx<10 else ''}{idx}_LL")
    G=nx.from_pandas_edgelist(df,'sourceStage','destinationStage',create_using=nx.DiGraph)
    # sheet edges: sourceStage -> destinationStage (supplier -> customer). Transpose to the code
    # convention A[i,j]=1 iff product i requires product j (row i = inputs of i).
    return nx.to_numpy_array(G).astype(float).T
def tiers(idx):
    sd=pd.read_excel('msom-willems.xls',sheet_name=f"{'0' if idx<10 else ''}{idx}_SD")
    v,c=np.unique(sd['relDepth'],return_counts=True); return 1+v.astype(int),c
def Rcurve(A, eps_grid, T=4000, seed=0):
    rng=np.random.default_rng(seed); K=A.shape[0]; Af=(np.asarray(A)>0)
    G=nx.from_numpy_array(Af.T.astype(int),create_using=nx.DiGraph)
    topo=list(nx.topological_sort(G)); inp=[np.where(Af[i])[0] for i in range(K)]
    xg=np.linspace(0,1,100); conf=1-1.0/K; best=np.zeros(len(eps_grid))
    for x in xg:
        B=rng.random((T,K))<x; Z=np.ones((T,K),bool)
        for i in topo:
            zi=~B[:,i]
            if len(inp[i]): zi=zi & Z[:,inp[i]].all(1)
            Z[:,i]=zi
        F=K-Z.sum(1)
        for e,eps in enumerate(eps_grid):
            if np.mean(F<=eps*K)>=conf: best[e]=x
    return best
def parallel_pairs(P):
    K=2*P;A=np.zeros((K,K)); [A.__setitem__((P+j,j),1) for j in range(P)]; return A

eps_grid=np.linspace(0,1,20); colors=sns.color_palette()

# ===== Figure 6 panels (Willems) =====
ids=[10,20,30]; A={i:load(i) for i in ids}; curves={}; auc={}
for i in ids:
    R=Rcurve(A[i],eps_grid); curves[i]=R; auc[i]=sum(R[k]*(eps_grid[k]-eps_grid[k-1]) for k in range(1,len(eps_grid)))
print("willems auc",{i:round(auc[i],3) for i in ids},flush=True)
# (a) tiers
big(); plt.figure(figsize=(FS,FS)); mx=0
for k,i in enumerate(ids):
    v,c=tiers(i); mx=max(mx,v.max()); plt.bar(v+0.25*k,c,0.25,color=colors[k],label=f'#{i}')
plt.xticks(np.arange(1,mx+1,2)); plt.xlim(0.5,mx+0.8)
plt.xlabel('Tier'); plt.ylabel('Number of nodes'); plt.title('Tier distribution'); plt.legend(title='Network')
plt.savefig('statistics.pdf',bbox_inches='tight')
# (b) R vs eps
big(); plt.figure(figsize=(FS,FS))
for k,i in enumerate(ids): plt.plot(eps_grid,curves[i],'o-',ms=4,color=colors[k],label=f'#{i} ({auc[i]:.2f})')
plt.xlabel(r'Tolerance $\varepsilon$'); plt.ylabel(r'$\hat R_G(\varepsilon)$'); plt.title('Effect of tolerance')
plt.ylim(bottom=0); plt.legend(title='Net (AUC)'); plt.savefig('resilience_monte_carlo_vs_eps_msom_willems.pdf',bbox_inches='tight')
# (c) bound ratios
bids=[1,3,8,10,13,14,15,20,22,30]; rUB=[]; rLB=[]
for idx in bids:
    a=load(idx); K=a.shape[0]; r=max(int((a.sum(1)==0).sum()),1)
    _,_,info=M.resilience_lb_theorem1(a,0.2,1); reach=info['Delta_actual']
    Rb=sum(Rcurve(a,eps_grid)[k]*(eps_grid[k]-eps_grid[k-1]) for k in range(1,len(eps_grid)))
    rUB.append(Rb/(K/(2*r))); rLB.append(Rb*2*reach)
big(); plt.figure(figsize=(FS,FS)); xs=np.arange(len(bids))
plt.plot(xs,rUB,'o-',color=colors[3],label=r'/ upper ($\propto K/r$)')
plt.plot(xs,rLB,'s-',color=colors[2],label=r'/ lower ($\propto$ reach)')
plt.axhline(1,ls='--',color='gray',lw=1.2); plt.yscale('log')
plt.xticks(xs,[f'#{i}' for i in bids],rotation=60); plt.xlabel('Network ID'); plt.ylabel(r'$\bar R_G$ / bound')
plt.title('Tightness of bounds'); plt.legend(); plt.savefig('resilience_bound_ratios.pdf',bbox_inches='tight')
print("ratios done",flush=True)
# (d) convergence
Ks=[60,150,400,1000,2500]; mc=[]; t1=[]
for P in [k//2 for k in Ks]:
    a=parallel_pairs(P); mc.append(mc_resilience_y(a,1,0.2,y=1.0,T=3000))
    _,lbr,_=M.resilience_lb_theorem1(a,0.2,1); t1.append(lbr)
big(); plt.figure(figsize=(FS,FS))
plt.plot(Ks,mc,'o-',label='Monte Carlo'); plt.plot(Ks,t1,'s-',label='Thm. 1 LB')
plt.axhline((0.2/2),ls=':',color='gray',label=r'$(\varepsilon/\Delta)^{1/n}$')
plt.xscale('log'); plt.xlabel('Number of products $K$'); plt.ylabel(r'$R_G(\varepsilon)$')
plt.title(r'Parallel pairs ($\Delta=2$)'); plt.legend(); plt.savefig('resilience_theorem1_convergence.pdf',bbox_inches='tight')
print("convergence done",flush=True)
print("ALL FIG6 DONE",flush=True)
