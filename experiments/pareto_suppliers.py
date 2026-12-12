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

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

eps = 0.2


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


def pareto_n(V, alpha):
    """n_i = floor(Pareto Type I(x_min=1, alpha)) >= 1;  P(n=1)=1-2^-alpha.

    Uses fixed uniforms V (one per product), so changing alpha only moves
    products across integer thresholds. Kept as float to avoid integer
    overflow in the heavy tail.
    """
    return np.floor(V ** (-1.0 / alpha))


def critical_x_het(A, n_arr, eps, T, seed, batch):
    """Per-scenario critical x at y=1 with heterogeneous supplier counts.

    A scenario fixes one uniform U_i per product; product i fails
    spontaneously at x iff U_i < x^{n_i}, i.e. iff tau_i = U_i^{1/n_i} < x
    (equivalent to all n_i suppliers failing). Batch b is drawn from
    default_rng([seed, b]), so every alpha, every supplier-count draw and
    every x reuse the same T scenarios (common random numbers). Product i
    fails iff theta_i < x with theta_i = min(tau_i, min over inputs of
    theta_j); the scenario has at most eps*K failures iff x <= the
    (floor(eps*K)+1)-th smallest theta.
    """
    K = A.shape[0]
    Af = np.asarray(A) > 0
    G = nx.from_numpy_array(Af.T.astype(int), create_using=nx.DiGraph)
    topo = list(nx.topological_sort(G))
    inputs = [np.where(Af[i])[0] for i in range(K)]
    m = int(np.floor(eps * K))
    xs = np.empty(T)
    for b0 in range(0, T, batch):
        B = min(batch, T - b0)
        U = np.random.default_rng([seed, b0]).random((B, K))
        theta = U ** (1.0 / n_arr)[None, :]
        for i in topo:  # suppliers before customers
            if len(inputs[i]):
                theta[:, i] = np.minimum(
                    theta[:, i], theta[:, inputs[i]].min(1)
                )
        xs[b0 : b0 + B] = np.partition(theta, m, axis=1)[:, m]
    return xs


def mc_resilience_het(A, n_arr, eps, T=100_000, seed=0, batch=5_000):
    """R_G(eps) at y=1 with heterogeneous supplier counts.

    Product i fails spontaneously w.p. x^{n_i}, then the failure cascades.
    Returns the largest x with Pr[failures <= eps*K] >= 1 - 1/K over the
    fixed set of T scenarios (see critical_x_het), computed exactly rather
    than on a grid of x values.
    """
    K = A.shape[0]
    xs = np.sort(critical_x_het(A, n_arr, eps, T, seed, batch))
    k = int(np.ceil((1 - 1.0 / K) * T))  # need >= k scenarios with x <= x*
    return float(min(xs[T - k], 1.0))


import time

nets = [
    ("Multi-tier sub", multitier(4, 20, 0.15, 2)),
    ("Multi-tier sup", multitier(8, 10, 0.30, 2)),
    ("Willems #10", load_willems(10)),
    ("Willems #20", load_willems(20)),
    ("Willems #30", load_willems(30)),
]
alphas = np.round(np.linspace(0.5, 4.0, 11), 3)
NDRAW, T = 6, 100_000  # supplier-count draws; failure scenarios
rows = []
for name, A in nets:
    t0 = time.time()
    K = A.shape[0]
    # fixed supplier-count uniforms (one row per draw) and one fixed set of
    # T failure scenarios (seed 0), shared by every alpha
    V = np.random.default_rng(1).random((NDRAW, K))
    for a in alphas:
        R = np.mean(
            [
                mc_resilience_het(A, pareto_n(V[d], a), eps, T=T)
                for d in range(NDRAW)
            ]
        )
        rows.append(
            dict(
                net=name,
                alpha=float(a),
                frac_single=float(1 - 2.0 ** (-a)),
                R=float(R),
            )
        )
    print(f"{name}: K={K} done ({time.time() - t0:.0f}s)", flush=True)
df = pd.DataFrame(rows)
df.to_csv("results/pareto_suppliers_results.csv", index=False)
print(df.pivot(index="alpha", columns="net", values="R").round(3).to_string())

# ---- figure: resilience vs Pareto exponent alpha, twin top axis = fraction
# single-sourced ----
sns.set_theme()
plt.rc("font", size=19)
plt.rc("axes", titlesize=21)
plt.rc("axes", labelsize=24)
plt.rc("xtick", labelsize=16)
plt.rc("ytick", labelsize=18)
plt.rc("legend", fontsize=15)
plt.rc("lines", markersize=7, linewidth=2.2)
colors = sns.color_palette()
short = {
    "Multi-tier sub": "MT-sub",
    "Multi-tier sup": "MT-sup",
    "Willems #10": "#10",
    "Willems #20": "#20",
    "Willems #30": "#30",
}
fig, ax = plt.subplots(figsize=(5.4, 5.0))
for k, (name, A) in enumerate(nets):
    d = df[df.net == name].sort_values("alpha")
    ax.plot(d.alpha, d.R, "o-", color=colors[k], label=short[name])
ax.set_xlabel(r"Pareto exponent $\alpha$")
ax.set_ylabel(r"$\hat R_G(\varepsilon)$")
ax.set_ylim(0, None)
ax.set_xlim(alphas.min() - 0.05, alphas.max() + 0.05)
ax.legend(
    loc="upper right",
    ncol=2,
    columnspacing=0.9,
    handletextpad=0.35,
    borderpad=0.3,
    framealpha=0.9,
)


def f2s(a):
    return 1 - 2.0 ** (-np.clip(a, 1e-6, None))


def s2f(f):
    return -np.log2(1 - np.clip(f, 1e-6, 1 - 1e-9))


sec = ax.secondary_xaxis("top", functions=(f2s, s2f))
sec.set_xticks([0.3, 0.5, 0.7, 0.9, 0.95])
sec.set_xlabel(r"Fraction single-sourced", fontsize=24)
sec.tick_params(labelsize=16)
ax.set_box_aspect(1)
plt.savefig("output/resilience_pareto_suppliers.pdf", bbox_inches="tight")
print("saved resilience_pareto_suppliers.pdf")
