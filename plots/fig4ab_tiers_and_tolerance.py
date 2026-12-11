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


def resilience_curve(A, eps_grid, T=4000, x_grid=None, seed=0):
    rng = np.random.default_rng(seed)
    K = A.shape[0]
    Af = np.asarray(A) > 0
    G = nx.from_numpy_array(Af.T.astype(int), create_using=nx.DiGraph)
    topo = list(nx.topological_sort(G))
    inputs = [np.where(Af[i])[0] for i in range(K)]
    if x_grid is None:
        x_grid = np.linspace(0, 1, 100)
    conf = 1 - 1.0 / K
    bestR = np.zeros(len(eps_grid))
    for x in x_grid:
        B = rng.random((T, K)) < x
        Z = np.ones((T, K), bool)
        for i in topo:  # y=1: product up iff not spont-down and all inputs up
            zi = ~B[:, i]
            inp = inputs[i]
            if len(inp):
                zi = zi & Z[:, inp].all(1)
            Z[:, i] = zi
        F = K - Z.sum(1)
        for e, eps in enumerate(eps_grid):
            if np.mean(F <= eps * K) >= conf:
                bestR[e] = x
    return bestR


def load(idx):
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


def tiers(idx):
    sd = pd.read_excel(
        "data/msom-willems.xls",
        sheet_name=f"{'0' if idx < 10 else ''}{idx}_SD",
    )
    vals, counts = np.unique(sd["relDepth"], return_counts=True)
    return 1 + vals.astype(int), counts


ids = [10, 20, 30]
A = {i: load(i) for i in ids}
eps = np.linspace(0, 1, 20)
auc = {}
curves = {}
for i in ids:
    R = resilience_curve(A[i], eps, T=4000, seed=0)
    curves[i] = R
    auc[i] = sum(R[k] * (eps[k] - eps[k - 1]) for k in range(1, len(eps)))
    print(f"#{i}: K={A[i].shape[0]:4d}  AUC(R_G)={auc[i]:.3f}", flush=True)


# ---- shared style (matches the new figures) ----
def style():
    sns.set_theme()
    plt.rc("font", size=core.SMALL_SIZE)
    plt.rc("axes", titlesize=24)
    plt.rc("axes", labelsize=28)
    plt.rc("xtick", labelsize=core.SMALL_SIZE)
    plt.rc("ytick", labelsize=core.SMALL_SIZE)
    plt.rc("legend", fontsize=0.8 * core.SMALL_SIZE)


# Panel (b): R vs eps
style()
plt.figure(figsize=(core.FIGSIZE, core.FIGSIZE))
colors = sns.color_palette()
for k, i in enumerate(ids):
    plt.plot(
        eps,
        curves[i],
        marker="o",
        ms=4,
        color=colors[k],
        label=f"Network #{i} (AUC: {auc[i]:.3f})",
    )
plt.xlabel(r"Tolerance $\varepsilon$")
plt.ylabel(r"$\hat R_G(\varepsilon)$")
plt.title("Effect of tolerance")
plt.ylim(bottom=0)
plt.legend()
plt.savefig(
    "output/resilience_monte_carlo_vs_eps_msom_willems.pdf",
    bbox_inches="tight",
)
print("saved panel (b)")

# Panel (a): tier distribution
style()
plt.figure(figsize=(core.FIGSIZE, core.FIGSIZE))
colors = sns.color_palette()
mx = 0
for k, i in enumerate(ids):
    v, c = tiers(i)
    mx = max(mx, v.max())
    plt.bar(v + 0.25 * k, c, 0.25, color=colors[k], label=f"Network #{i}")
plt.xticks(np.arange(1, mx + 1))
plt.xlim(0.5, mx + 0.8)
plt.xlabel("Tier")
plt.ylabel("Number of nodes")
plt.title("Tier distribution")
plt.legend()
plt.savefig("output/statistics.pdf", bbox_inches="tight")
print("saved panel (a)")

# ---- Table EC.3: network statistics (paper orientation: edge i -> j iff j
# requires i) ----
print(
    "\nTable EC.3: K, avg. degree |E|/K, density |E|/(K^2-K), mu (max "
    "#customers), m (max #inputs), Rbar (AUC), 1-1/K"
)
for i in ids:
    Ap = A[i].T
    K = Ap.shape[0]
    E = int(Ap.sum())
    print(
        f"#{i}: K={K}  avg.deg={E / K:.2f}  density={E / (K * K - K):.3f}  "
        f"mu={int(Ap.sum(1).max())}  "
        f"m={int(Ap.sum(0).max())}  Rbar={auc[i]:.3f}  "
        f"conf={100 * (1 - 1 / K):.2f}%"
    )
