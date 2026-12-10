import sys; sys.path.insert(0,"."); import numpy as np, networkx as nx, pandas as pd, main as M, bindata
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, seaborn as sns

def ancestors(A):
    G=nx.from_numpy_array((np.asarray(A).T>0).astype(int),create_using=nx.DiGraph)
    return [np.array(sorted(nx.ancestors(G,i)|{i}),dtype=int) for i in range(A.shape[0])]
def u_within(x,n,rho,N=20000):
    I=np.eye(n); mp=np.clip(x,1e-6,1-1e-6)*np.ones(n); bc=rho*(1-I)+I
    cp=bindata.bincorr2commonprob(bincorr=bc, margprob=mp)   # raises if infeasible
    return bindata.rmvbin(N=N, commonprob=cp, margprob=mp).prod(1).mean()
def R_corr(A,n,eps,rho,T=6000,seed=0):
    rng=np.random.default_rng(seed); K=A.shape[0]; anc=ancestors(A)
    grid=np.linspace(0.01,1.0,70); conf=1-1.0/K; best=0.0
    for x in grid:
        try: u=u_within(x,n,rho)
        except Exception: u=x**n        # fall back to iid if joint infeasible at this x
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

eps,n=0.2,3
rhos=[-0.15,-0.10,-0.05,0.0,0.05,0.10,0.20,0.30]
nets={1:load_willems(1),2:load_willems(2),3:load_willems(3)}
rows=[]
for idx,A in nets.items():
    for rho in rhos:
        rows.append(dict(net=idx,rho=rho,R=R_corr(A,n,eps,rho)))
df=pd.DataFrame(rows); df.to_csv('r2_negative_corr_results.csv',index=False)
print(df.pivot(index='rho',columns='net',values='R').round(3).to_string())

sns.set_theme()
plt.rc('font', size=M.SMALL_SIZE); plt.rc('axes', titlesize=M.SMALL_SIZE)
plt.rc('axes', labelsize=M.MEDIUM_SIZE); plt.rc('xtick', labelsize=M.SMALL_SIZE)
plt.rc('ytick', labelsize=M.SMALL_SIZE); plt.rc('legend', fontsize=0.85*M.SMALL_SIZE)
plt.figure(figsize=(M.FIGSIZE,M.FIGSIZE)); colors=sns.color_palette()
for k,idx in enumerate(nets):
    d=df[df.net==idx]; plt.plot(d.rho,d.R,marker='o',color=colors[k],label=f'Network #{idx}')
plt.axvline(0,ls=':',color='gray'); plt.axvspan(-0.16,0,alpha=0.08,color='green')
plt.text(-0.14,plt.ylim()[1]*0.92,'anti-\ncorrelated',fontsize=10,color='green')
plt.xlabel(r'Correlation $\rho$'); plt.ylabel(r'$\hat R_G(\varepsilon)$')
plt.title('Negative vs. positive correlation ($n=3$)'); plt.ylim(bottom=0); plt.legend()
plt.savefig('resilience_negative_correlation.pdf', bbox_inches='tight'); print("saved")
