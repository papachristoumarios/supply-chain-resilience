import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)  # paths below are relative to the repository root
os.makedirs("output", exist_ok=True)
import matplotlib
import networkx as nx
import numpy as np
import pandas as pd

import resilience.core as core

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def ancestors(A):
    G = nx.from_numpy_array(
        (np.asarray(A).T > 0).astype(int), create_using=nx.DiGraph
    )
    return [
        np.array(sorted(nx.ancestors(G, i) | {i}), dtype=int)
        for i in range(A.shape[0])
    ]


def mc_resilience_narr(A, n_arr, eps, T=5000, grid=None, seed=0):
    rng = np.random.default_rng(seed)
    K = A.shape[0]
    anc = ancestors(A)
    n_arr = np.asarray(n_arr, float)
    if grid is None:
        grid = np.linspace(1e-4, 1.0, 200)
    conf = 1 - 1.0 / K
    best = 0.0
    for x in grid:
        u = x**n_arr
        B = rng.random((T, K)) < u
        F = np.zeros(T, int)
        for i in range(K):
            F += B[:, anc[i]].any(1)
        if np.mean(F <= eps * K) >= conf:
            best = x
        else:
            break
    return best


def multitier(w, D, p, s=0):
    rng = np.random.default_rng(s)
    K = w * D
    A = np.zeros((K, K))
    for d in range(D - 1):
        for a in range(w):
            for b in range(w):
                if rng.random() < p:
                    A[(d + 1) * w + b, d * w + a] = 1
    return A


def load_willems(idx):
    df = pd.read_excel(
        "data/msom-willems.xls",
        sheet_name=f"{'0' if idx < 10 else ''}{idx}_LL",
    )
    G = nx.from_pandas_edgelist(
        df, "sourceStage", "destinationStage", create_using=nx.DiGraph
    )
    # sheet edges: sourceStage -> destinationStage (supplier -> customer).
    # Transpose to the code
    # convention A[i,j]=1 iff product i requires product j (row i = inputs of
    # i).
    return nx.to_numpy_array(G).astype(float).T


# heterogeneous supplier-count vector with given MEAN nbar and a fraction q
# single-sourced (n=1)
def het_narr(K, nbar, q, seed=0):
    rng = np.random.default_rng(seed)
    n = np.full(K, nbar, float)
    if q > 0:
        k = int(round(q * K))
        idx = rng.choice(K, k, replace=False)
        n[idx] = 1
        # raise the rest so the mean stays nbar
        rest = [i for i in range(K) if i not in idx]
        if rest:
            n[rest] = (nbar * K - k * 1) / len(rest)
    return np.maximum(np.round(n).astype(int), 1)


eps = 0.2
nets = {
    "Multi-tier (w=4,D=20,p=.15)": multitier(4, 20, 0.15, 2),
    "Willems \\#10": load_willems(10),
}
# (a) mean effect: homogeneous n in 1..6 ; (b) heterogeneity at fixed mean: q
# single-sourced
rows = []
for name, A in nets.items():
    K = A.shape[0]
    for nbar in [1, 2, 3, 4, 5, 6]:
        Rhom = mc_resilience_narr(A, np.full(K, nbar), eps, T=4000)
        rows.append(dict(net=name, kind="homogeneous", nbar=nbar, q=0, R=Rhom))
    # heterogeneity at fixed mean nbar=4: vary fraction single-sourced
    for q in [0.0, 0.1, 0.25, 0.5]:
        narr = het_narr(K, 4, q, seed=1)
        Rhet = mc_resilience_narr(A, narr, eps, T=4000)
        rows.append(
            dict(
                net=name,
                kind="hetero(mean=4)",
                nbar=narr.mean(),
                q=q,
                R=Rhet,
                nmin=int(narr.min()),
            )
        )
df = pd.DataFrame(rows)
df.to_csv("results/heterogeneity_results.csv", index=False)
print(df.round(3).to_string(index=False))

# ---------------- figure (seaborn style, matching correlations.ipynb)
# ----------------
sns.set_theme()
plt.rc("font", size=core.SMALL_SIZE)
plt.rc("axes", titlesize=core.SMALL_SIZE)
plt.rc("axes", labelsize=core.MEDIUM_SIZE)
plt.rc("xtick", labelsize=core.SMALL_SIZE)
plt.rc("ytick", labelsize=core.SMALL_SIZE)
plt.rc("legend", fontsize=0.8 * core.SMALL_SIZE)
fig, ax = plt.subplots(1, 2, figsize=(2 * core.FIGSIZE, core.FIGSIZE))
short = {
    "Multi-tier (w=4,D=20,p=.15)": "Multi-tier",
    "Willems \\#10": "Network #10 (Willems, 2008)",
}
for name, A in nets.items():
    d = df[(df.net == name) & (df.kind == "homogeneous")]
    ax[0].plot(d.nbar, d.R, marker="o", label=short[name])
    h = df[(df.net == name) & (df.kind == "hetero(mean=4)")]
    ax[1].plot(h.q, h.R, marker="s", label=short[name])
ax[0].set_xlabel("Suppliers per product $n$")
ax[0].set_ylabel(r"$\hat R_G(\varepsilon)$")
ax[0].set_title("(a) Homogeneous multi-sourcing")
ax[0].legend()
ax[1].set_xlabel("Fraction single-sourced")
ax[1].set_ylabel(r"$\hat R_G(\varepsilon)$")
ax[1].set_title(r"(b) Bottlenecks (mean $n=4$)")
ax[1].legend()
plt.tight_layout()
plt.savefig("output/resilience_heterogeneity.pdf", bbox_inches="tight")
print("saved resilience_heterogeneity.pdf")
