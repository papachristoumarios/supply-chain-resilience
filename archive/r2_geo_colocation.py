import sys; sys.path.insert(0,"."); import numpy as np, networkx as nx, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, seaborn as sns
eps, N = 0.2, 4                         # N = suppliers per product; co-location makes them fail together

def multitier(w, D, p, s=0):
    rng = np.random.default_rng(s); K = w*D; A = np.zeros((K, K))
    for d in range(D-1):
        for a in range(w):
            for b in range(w):
                if rng.random() < p: A[(d+1)*w+b, d*w+a] = 1
    return A
def load_willems(idx):
    df = pd.read_excel('msom-willems.xls', sheet_name=f"{'0' if idx<10 else ''}{idx}_LL")
    G = nx.from_pandas_edgelist(df, 'sourceStage', 'destinationStage', create_using=nx.DiGraph)
    # sheet edges: sourceStage -> destinationStage (supplier -> customer). Transpose to the code
    # convention A[i,j]=1 iff product i requires product j (row i = inputs of i).
    return nx.to_numpy_array(G).astype(float).T

def R_colocation(A, n, rho, eps, T=1500, seed=0):
    """R_G(eps) at y=1 with a binary one-factor regional shock: supplier s follows the product's
    regional shock C_i~Ber(x) w.p. a=sqrt(rho), else fails idiosyncratically B_s~Ber(x)."""
    rng = np.random.default_rng(seed); K = A.shape[0]; Af = (np.asarray(A) > 0)
    G = nx.from_numpy_array(Af.T.astype(int), create_using=nx.DiGraph); topo = list(nx.topological_sort(G))
    inputs = [np.where(Af[i])[0] for i in range(K)]
    conf = 1 - 1.0/K; best = 0.0; a = np.sqrt(rho)
    for x in np.linspace(1e-3, 1-1e-3, 200):
        M = rng.random((T, K, n)) < a                                      # does supplier follow the regional shock?
        C = (rng.random((T, K)) < x)[:, :, None]                           # regional common shock C_i ~ Ber(x)
        Bs = rng.random((T, K, n)) < x                                     # idiosyncratic supplier failures ~ Ber(x)
        B = np.where(M, C, Bs).all(2)                                      # product fails iff all n suppliers fail
        S = np.ones((T, K), bool)
        for i in topo:
            zi = ~B[:, i]; inp = inputs[i]
            if len(inp): zi = zi & S[:, inp].all(1)
            S[:, i] = zi
        if np.mean((K - S.sum(1)) <= eps*K) >= conf: best = x
        else: break
    return best

nets = [('Multi-tier sub', multitier(4, 20, 0.15, 2)), ('Multi-tier sup', multitier(8, 10, 0.30, 2)),
        ('Willems #10', load_willems(10)), ('Willems #20', load_willems(20)), ('Willems #30', load_willems(30))]
rhos = np.round(np.linspace(0.0, 1.0, 11), 3)
rows = []
for name, A in nets:
    for r in rhos:
        R = np.mean([R_colocation(A, N, r, eps, seed=s) for s in range(3)])
        rows.append(dict(net=name, rho=float(r), neff=float(1 + (N-1)*(1-r)), R=float(R)))
    print(f"{name}: K={A.shape[0]} done", flush=True)
df = pd.DataFrame(rows); df.to_csv('r2_geo_colocation_results.csv', index=False)
print(df.pivot(index='rho', columns='net', values='R').round(3).to_string())

# ---- figure: resilience vs geographic co-location, twin top axis = effective independent suppliers ----
sns.set_theme()
plt.rc('font', size=19); plt.rc('axes', titlesize=20); plt.rc('axes', labelsize=23)
plt.rc('xtick', labelsize=15); plt.rc('ytick', labelsize=17); plt.rc('legend', fontsize=13); plt.rc('lines', markersize=7, linewidth=2.0)
colors = sns.color_palette()
short = {'Multi-tier sub': 'MT-sub', 'Multi-tier sup': 'MT-sup', 'Willems #10': '#10', 'Willems #20': '#20', 'Willems #30': '#30'}
fig, ax = plt.subplots(figsize=(5.4, 5.0))
for k, (name, A) in enumerate(nets):
    d = df[df.net == name].sort_values('rho')
    ax.plot(d.rho, d.R, 'o-', color=colors[k], label=short[name])
ax.set_xlabel(r'Geographic co-location $\rho$'); ax.set_ylabel(r'$\hat R_G(\varepsilon)$')
ax.set_ylim(0, None); ax.set_xlim(-0.03, 1.03)
ax.legend(loc='upper right', ncol=2, columnspacing=0.9, handletextpad=0.35, borderpad=0.3, framealpha=0.9)
r2n = lambda r: 1 + (N-1)*(1-np.clip(r, 0, 1)); n2r = lambda ne: 1 - (np.clip(ne, 1, N)-1)/(N-1)
sec = ax.secondary_xaxis('top', functions=(r2n, n2r)); sec.set_xticks([4, 3, 2, 1])
sec.set_xlabel(r'Effective independent suppliers', fontsize=15)
ax.set_box_aspect(1)
plt.savefig('resilience_geo_colocation.pdf', bbox_inches='tight'); print("saved resilience_geo_colocation.pdf")
