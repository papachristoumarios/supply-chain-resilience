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

import resilience.core as core  # noqa: F401 (sets the plot style)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

eps, n = 0.2, 1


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


def critical_x_y(A, n, eps, y, T, seed, batch):
    """Per-scenario critical x with per-edge decoupling y.

    A scenario fixes one uniform U_i per product (product i fails
    spontaneously at x iff U_i < x^n, i.e. iff tau_i = U_i^{1/n} < x) and
    one uniform E_e per edge (edge retained iff E_e < y). Batch b is drawn
    from default_rng([seed, b]), so every y and every x reuse the same T
    scenarios (common random numbers); raising the coverage only removes
    edges. Product i fails iff theta_i < x with theta_i = min(tau_i, min over
    retained inputs of theta_j); the scenario has at most eps*K failures iff
    x <= the (floor(eps*K)+1)-th smallest theta.
    """
    K = A.shape[0]
    Af = np.asarray(A) > 0
    G = nx.from_numpy_array(Af.T.astype(int), create_using=nx.DiGraph)
    topo = list(nx.topological_sort(G))  # suppliers before customers
    inputs = [np.where(Af[i])[0] for i in range(K)]
    off = np.concatenate([[0], np.cumsum([len(j) for j in inputs])])
    m = int(np.floor(eps * K))
    xs = np.empty(T)
    for b0 in range(0, T, batch):
        B = min(batch, T - b0)
        rng = np.random.default_rng([seed, b0])
        U = rng.random((B, K))
        kept = rng.random((B, off[-1])) < y
        theta = U ** (1.0 / n)
        for i in topo:
            if len(inputs[i]):
                up = np.where(
                    kept[:, off[i] : off[i + 1]], theta[:, inputs[i]], np.inf
                ).min(1)
                theta[:, i] = np.minimum(theta[:, i], up)
        xs[b0 : b0 + B] = np.partition(theta, m, axis=1)[:, m]
    return xs


def mc_resilience_y(A, n, eps, y=1.0, T=100_000, seed=0, batch=5_000):
    """R_G(eps; y): largest x with Pr[failures <= eps*K] >= 1 - 1/K over the
    fixed set of T scenarios (see critical_x_y), computed exactly rather than
    on a grid of x values."""
    K = A.shape[0]
    xs = np.sort(critical_x_y(A, n, eps, y, T, seed, batch))
    k = int(np.ceil((1 - 1.0 / K) * T))  # need >= k scenarios with x <= x*
    return float(min(xs[T - k], 1.0))


# managerial lever: inventory coverage gamma (prob buffer outlasts a
# disruption) -> per-edge decoupling y = 1 - gamma
gammas = np.round(np.linspace(0.0, 0.98, 40), 4)
nets = [
    (
        "Multi-tier sub",
        multitier(4, 20, 0.15, 2),
        0.6,
        # subcritical/resilient multi-tier configuration (pr=0.6); 3rd entry =
        # mu
    ),
    (
        "Multi-tier sup",
        multitier(8, 10, 0.30, 2),
        2.4,
    ),  # supercritical/fragile multi-tier configuration (pr=2.4)
    ("Willems #10", load_willems(10), 27),
    ("Willems #20", load_willems(20), 29),
    ("Willems #30", load_willems(30), 2),
]

rows = []
for name, A, ystar in nets:
    for g in gammas:
        y = 1 - g
        # one fixed set of 100,000 scenarios (seed 0) for every gamma
        R = mc_resilience_y(A, n, eps, y=y)
        rows.append(dict(net=name, gamma=float(g), y=float(y), R=float(R)))
    print(f"{name}: K={A.shape[0]} done", flush=True)
df = pd.DataFrame(rows)
df.to_csv("results/buffer_investment_results.csv", index=False)
print(df.pivot(index="gamma", columns="net", values="R").round(3).to_string())

# ---- figure: resilience vs buffer investment, twin top axis = induced
# decoupling y ----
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
dtar = 0.075  # target resilience delta_target
ax.axhline(
    dtar, color="0.35", ls=(0, (5, 3)), lw=1.5, zorder=2, label="target"
)
for k, (name, A, mu) in enumerate(nets):
    d = df[df.net == name].sort_values("gamma")
    g = d.gamma.values
    R = d.R.values
    ax.plot(g, R, "o-", color=colors[k], label=short.get(name, name))
    # gamma_target: smallest excess inventory at which resilience reaches the
    # target delta_target
    gt = (
        0.0
        if R[0] >= dtar
        else next(
            (
                np.interp(dtar, [R[i - 1], R[i]], [g[i - 1], g[i]])
                for i in range(1, len(g))
                if R[i - 1] < dtar <= R[i]
            ),
            None,
        )
    )
    if gt is not None:
        ax.plot(
            [gt],
            [dtar],
            marker="*",
            ms=20,
            color=colors[k],
            mec="black",
            mew=0.9,
            zorder=6,
            ls="none",
        )
ax.set_xlabel(r"Inventory coverage $\gamma$")
ax.set_ylabel(r"$\hat R_G(\varepsilon)$")
ax.set_ylim(0, 0.205)
ax.set_xlim(-0.02, 1.0)
ax.legend(
    loc="upper center",
    ncol=3,
    columnspacing=0.9,
    handletextpad=0.35,
    borderpad=0.3,
    framealpha=0.9,
)
sec = ax.secondary_xaxis("top", functions=(lambda g: 1 - g, lambda y: 1 - y))
sec.set_xticks([1.0, 0.8, 0.6, 0.4, 0.2, 0.05])
sec.set_xlabel(r"Target structural decoupling", fontsize=24)
sec.tick_params(labelsize=16)
ax.set_box_aspect(1)
plt.savefig("output/resilience_buffer_investment.pdf", bbox_inches="tight")
print("saved resilience_buffer_investment.pdf")
