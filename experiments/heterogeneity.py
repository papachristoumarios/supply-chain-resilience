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
from resilience.yaware import mc_resilience_y

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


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
# The single-sourced products are the first k of one fixed random ordering,
# so the bottleneck set only grows with q.
def het_narr(K, nbar, q, seed=0):
    perm = np.random.default_rng(seed).permutation(K)
    n = np.full(K, nbar, float)
    if q > 0:
        k = int(round(q * K))
        idx = perm[:k]
        n[idx] = 1
        # raise the rest so the mean stays nbar
        rest = perm[k:]
        if len(rest):
            n[rest] = (nbar * K - k * 1) / len(rest)
    return np.maximum(np.round(n).astype(int), 1)


eps = 0.2
NORD = 500  # random choices of the single-sourced products (panel b)
nets = {
    "Multi-tier (w=4,D=20,p=.15)": multitier(4, 20, 0.15, 2),
    "Willems \\#10": load_willems(10),
}
# (a) mean effect: homogeneous n in 1..6 ; (b) heterogeneity at fixed mean: q
# single-sourced
rows, draws = [], []
for name, A in nets.items():
    K = A.shape[0]
    for nbar in [1, 2, 3, 4, 5, 6]:
        # one fixed set of 100,000 scenarios (seed 0) for every case:
        # product i fails spontaneously iff U_i < x^{n_i}; y = 1
        Rhom = mc_resilience_y(A, np.full(K, nbar), eps, y=1.0)
        rows.append(dict(net=name, kind="homogeneous", nbar=nbar, q=0, R=Rhom))
    # heterogeneity at fixed mean nbar=4: vary fraction single-sourced.
    # Resilience depends strongly on WHICH products are single-sourced, so
    # average over NORD random orderings (seeds 0..NORD-1) and report a 95%
    # confidence interval for the mean; every ordering uses the same fixed
    # scenarios. Per-ordering results go to heterogeneity_draws.csv.
    for q in [0.0, 0.1, 0.25, 0.5]:
        if q == 0:  # no single-sourced products: all orderings coincide
            Rs = np.full(NORD, mc_resilience_y(A, het_narr(K, 4, 0), eps))
        else:
            Rs = np.array(
                [
                    mc_resilience_y(A, het_narr(K, 4, q, seed=s), eps, y=1.0)
                    for s in range(NORD)
                ]
            )
        draws += [dict(net=name, q=q, seed=s, R=r) for s, r in enumerate(Rs)]
        half = 1.96 * Rs.std(ddof=1) / np.sqrt(NORD)
        narr = het_narr(K, 4, q, seed=0)  # mean and min do not depend on seed
        rows.append(
            dict(
                net=name,
                kind="hetero(mean=4)",
                nbar=narr.mean(),
                q=q,
                R=float(Rs.mean()),
                nmin=int(narr.min()),
                R_ci_lo=float(Rs.mean() - half),
                R_ci_hi=float(Rs.mean() + half),
            )
        )
df = pd.DataFrame(rows)
df.to_csv("results/heterogeneity_results.csv", index=False)
pd.DataFrame(draws).to_csv("results/heterogeneity_draws.csv", index=False)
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
    (line,) = ax[1].plot(h.q, h.R, marker="s", label=short[name])
    ax[1].fill_between(
        h.q, h.R_ci_lo, h.R_ci_hi, color=line.get_color(), alpha=0.2, lw=0
    )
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
