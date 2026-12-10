import sys; sys.path.insert(0,"."); import numpy as np, networkx as nx, pandas as pd, main as M
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, seaborn as sns

def ancestors(A):
    G=nx.from_numpy_array((np.asarray(A).T>0).astype(int),create_using=nx.DiGraph)
    return [np.array(sorted(nx.ancestors(G,i)|{i}),dtype=int) for i in range(A.shape[0])]
def R_corr(A, n, eps, rho, mode='correlated_suppliers', T=8000, seed=0):
    # within-product correlation: products fail iid across with marginal u(x;rho) (Bahadur)
    rng=np.random.default_rng(seed); K=A.shape[0]; anc=ancestors(A)
    grid=np.linspace(1e-4,1.0,250); conf=1-1.0/K; best=0.0
    for x in grid:
        u=M.calculate_failure_probability_bahadur(x, n, K, rho, mode=mode)
        if not (0<=u<=1): break
        B=rng.random((T,K))<u; F=np.zeros(T,int)
        for i in range(K): F+=B[:,anc[i]].any(1)
        if np.mean(F<=eps*K)>=conf: best=x
        else: break
    return best
def load_willems(idx):
    df=pd.read_excel('msom-willems.xls',sheet_name=f"{'0' if idx<10 else ''}{idx}_LL")
    G=nx.from_pandas_edgelist(df,'sourceStage','destinationStage',create_using=nx.DiGraph)
    # sheet edges: sourceStage -> destinationStage (supplier -> customer). Transpose to the code
    # convention A[i,j]=1 iff product i requires product j (row i = inputs of i).
    return nx.to_numpy_array(G).astype(float).T

eps,n=0.2,10
nets={1:load_willems(1),2:load_willems(2),3:load_willems(3)}
rhos=np.array([0,0.02,0.05,0.1,0.15,0.2,0.25,0.3])
rows=[]
for idx,A in nets.items():
    for rho in rhos:
        R=R_corr(A,n,eps,rho)
        rows.append(dict(net=idx,rho=rho,R=R))
df=pd.DataFrame(rows); df.to_csv('r2_corr_sensitivity_results.csv',index=False)
print(df.pivot(index='rho',columns='net',values='R').round(3).to_string())
# slope estimate (modest regime, rho<=0.1)
for idx in nets:
    d=df[(df.net==idx)&(df.rho<=0.1)]
    slope=np.polyfit(d.rho,d.R,1)[0]
    print(f"net {idx}: R(0)={df[(df.net==idx)&(df.rho==0)].R.values[0]:.3f}, dR/drho|small ~ {slope:.2f}")

# ---------------- figure (seaborn style) ----------------
sns.set_theme()
plt.rc('font', size=M.SMALL_SIZE); plt.rc('axes', titlesize=M.SMALL_SIZE)
plt.rc('axes', labelsize=M.MEDIUM_SIZE); plt.rc('xtick', labelsize=M.SMALL_SIZE)
plt.rc('ytick', labelsize=M.SMALL_SIZE); plt.rc('legend', fontsize=0.9*M.SMALL_SIZE)
plt.figure(figsize=(M.FIGSIZE, M.FIGSIZE))
for idx in nets:
    d=df[df.net==idx]
    plt.plot(d.rho, d.R, marker='o', label=f'Network #{idx}')
plt.xlabel(r'Correlation $\rho$'); plt.ylabel(r'$\hat R_G(\varepsilon)$')
plt.title('Within-product correlation (Willems, 2008)')
plt.ylim(bottom=0); plt.legend()
plt.savefig('resilience_correlation_sensitivity.pdf', bbox_inches='tight')
print("saved resilience_correlation_sensitivity.pdf")
