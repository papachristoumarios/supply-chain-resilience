import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)  # paths below are relative to the repository root
os.makedirs("output", exist_ok=True)
import time

import matplotlib
import networkx as nx
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

eps, N = 0.2, 4  # N suppliers per product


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


def topo_inputs(A):
    Af = np.asarray(A) > 0
    K = A.shape[0]
    G = nx.from_numpy_array(Af.T.astype(int), create_using=nx.DiGraph)
    return list(nx.topological_sort(G)), [np.where(Af[i])[0] for i in range(K)]


def critical_x(A, topo, inputs, n, phi, L, h, mode, T, seed, batch):
    """Per-scenario critical failure probability under a fixed scenario set.

    A scenario fixes, for every supplier, a uniform W (independent mode), a
    uniform U and a region index R (supplier sits in its product's home
    region iff U < phi, else in region R), and, for every region, a uniform V
    (region struck iff V < x). Batch b is drawn from default_rng([seed, b]),
    so every phi, every x and both modes reuse the same T scenarios (common
    random numbers).

    A supplier fails at x iff its uniform (W, or V of its region) is < x; a
    product fails spontaneously iff all n suppliers fail, i.e. iff
    tau_i = max over its suppliers < x, and fails iff tau_j < x for some j in
    {i} or its ancestors (cascade at y=1), i.e. iff theta_i < x with
    theta_i = min(tau_i, min over inputs of theta_j). The scenario has at
    most eps*K failures iff x <= the (floor(eps*K)+1)-th smallest theta.
    """
    K = A.shape[0]
    m = int(np.floor(eps * K))
    xs = np.empty(T)
    for b0 in range(0, T, batch):
        B = min(batch, T - b0)
        rng = np.random.default_rng([seed, b0])
        W = rng.random((B, K, n))
        U = rng.random((B, K, n))
        R = rng.integers(0, L, (B, K, n))
        V = rng.random((B, L))
        if mode == "independent":
            tau = W.max(2)
        else:
            loc = np.where(U < phi, h[None, :, None], R).reshape(B, K * n)
            tau = np.take_along_axis(V, loc, 1).reshape(B, K, n).max(2)
        theta = tau
        for i in topo:  # suppliers before customers
            if len(inputs[i]):
                theta[:, i] = np.minimum(
                    theta[:, i], theta[:, inputs[i]].min(1)
                )
        xs[b0 : b0 + B] = np.partition(theta, m, axis=1)[:, m]
    return xs


def resilience_spec(
    A, topo, inputs, n, phi, L, h, mode, T=100_000, seed=0, batch=2_000
):
    """Resilience under region shocks at specialization level phi.

    Compares region shocks (mode='regional') with location-blind independent
    failures (mode='independent'). Each product i has home region h[i]; each
    supplier sits in the home region w.p. phi, else in a random region. A
    region is struck w.p. x; a supplier fails iff its region is struck.
    Product fails iff all n suppliers fail; then cascade at y=1.

    Returns the largest x with Pr[failures <= eps*K] >= 1 - 1/K over the
    fixed set of T scenarios (see critical_x), computed exactly rather than
    on a grid of x values.
    """
    K = A.shape[0]
    xs = np.sort(
        critical_x(A, topo, inputs, n, phi, L, h, mode, T, seed, batch)
    )
    k = int(np.ceil((1 - 1.0 / K) * T))  # need >= k scenarios with x <= x*
    return float(min(xs[T - k], 1.0))


if "--test" in sys.argv:
    for nm, A in [
        ("MT-sub", multitier(4, 20, 0.15, 2)),
        ("MT-sup", multitier(8, 10, 0.30, 2)),
        ("#30", load_willems(30)),
    ]:
        K = A.shape[0]
        L = 2 * K
        h = np.arange(K) % L
        topo, inp = topo_inputs(A)
        ind = resilience_spec(A, topo, inp, N, 0, L, h, "independent")
        reg = {
            p: round(resilience_spec(A, topo, inp, N, p, L, h, "regional"), 3)
            for p in [0.0, 0.5, 1.0]
        }
        print(f"{nm}: K={K} L={L} indep(flat)={ind:.3f} | regional {reg}")
    sys.exit()

nets = [
    ("Multi-tier sub", multitier(4, 20, 0.15, 2)),
    ("Multi-tier sup", multitier(8, 10, 0.30, 2)),
    ("Willems #10", load_willems(10)),
    ("Willems #20", load_willems(20)),
    ("Willems #30", load_willems(30)),
]
phis = np.round(np.linspace(0.0, 1.0, 11), 3)
rows = []
for name, A in nets:
    # L = 2K total regions (dispersion at phi=0); G = K//6 distinct HOME
    # regions, so ~6 products share
    # a home region -> specialization creates BOTH within-product co-location
    # and between-product clustering.
    t0 = time.time()
    K = A.shape[0]
    L = 2 * K
    G = max(K // 6, 4)
    h = np.arange(K) % G
    topo, inp = topo_inputs(A)
    # one fixed set of 100,000 scenarios (seed 0) for every phi and mode
    ind = resilience_spec(A, topo, inp, N, 0.0, L, h, "independent")
    for p in phis:
        reg = resilience_spec(A, topo, inp, N, p, L, h, "regional")
        rows.append(
            dict(
                net=name,
                phi=float(p),
                R_regional=float(reg),
                R_independent=float(ind),
            )
        )
    print(f"{name}: K={K} done ({time.time() - t0:.0f}s)", flush=True)
df = pd.DataFrame(rows)
df.to_csv("results/specialization_results.csv", index=False)
print(
    df.pivot(index="phi", columns="net", values="R_regional")
    .round(3)
    .to_string()
)

# ---- figure: resilience vs specialization; regional (solid) vs location-blind
# independent (dashed) ----
sns.set_theme()
plt.rc("font", size=19)
plt.rc("axes", titlesize=20)
plt.rc("axes", labelsize=23)
plt.rc("xtick", labelsize=15)
plt.rc("ytick", labelsize=17)
plt.rc("legend", fontsize=12.5)
plt.rc("lines", markersize=6.5, linewidth=2.0)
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
    d = df[df.net == name].sort_values("phi")
    ax.plot(d.phi, d.R_regional, "o-", color=colors[k], label=short[name])
    ax.axhline(
        d.R_independent.iloc[0],
        ls=(0, (4, 3)),
        color=colors[k],
        lw=1.3,
        alpha=0.55,
    )
ax.plot([], [], color="0.4", lw=1.6, label="regional")
ax.plot([], [], ls=(0, (4, 3)), color="0.4", lw=1.4, label="independent")
ax.set_xlabel(r"Specialization $\varphi = \sqrt{\rho}$")
ax.set_ylabel(r"$\hat R_G(\varepsilon)$")
ax.set_ylim(0, None)
ax.set_xlim(-0.03, 1.03)
ax.legend(
    loc="upper right",
    ncol=2,
    columnspacing=0.8,
    handletextpad=0.35,
    borderpad=0.3,
    framealpha=0.9,
)


# top axis: Ellison-Glaeser dartboard index gamma = phi^2 (exact for this
# construction)
def p2g(p):
    return np.clip(p, 0, None) ** 2


def g2p(g):
    return np.sqrt(np.clip(g, 0, None))


sec = ax.secondary_xaxis("top", functions=(p2g, g2p))
sec.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
sec.set_xlabel(r"Dartboard index $\varphi^2$", fontsize=23)
sec.tick_params(labelsize=15)
ax.set_box_aspect(1)
plt.savefig("output/resilience_specialization.pdf", bbox_inches="tight")
print("saved resilience_specialization.pdf")
