"""Monte Carlo resilience of Willems #1-#3 under correlated failures.

Data for Figure EC.5, panels (a)-(c).

Failure model: exchangeable binary failure indicators with marginal x and
pairwise correlation rho (n suppliers per product, x = supplier failure
probability). For rho > 0 they are drawn with bindata.rmvbin (thresholded
latent multivariate normal); for rho < 0 with the exact exchangeable sampler
exch_negative below. Both match the marginals and pairwise correlations
only; higher-order dependence is NOT the Bahadur parameterization used for
the bounds (an exchangeable pairwise-only Bahadur law on d units is valid
only for rho <= 2/d). See Appendix EC.9.5.

Modes:
  correlated_suppliers : the n suppliers of each product are correlated;
                         products independent (within-product).
  correlated_products  : spontaneous product failures Y_i (marginal x^n)
                         are correlated across the K products; suppliers
                         within a product independent (between-product).
  correlated_all       : all N = n*K suppliers are correlated (joint).
The rho grid for each (network, mode) is read from the existing
results_correlation_msom_willems.csv, so the recomputation is done at
exactly the same points as the published figure.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)  # paths below are relative to the repository root
os.makedirs("output", exist_ok=True)
import sys
import time
import warnings

import bindata
import networkx as nx
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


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


def ancestors(A):
    G = nx.from_numpy_array(
        (np.asarray(A).T > 0).astype(int), create_using=nx.DiGraph
    )
    return [
        np.array(sorted(nx.ancestors(G, i) | {i}), dtype=int)
        for i in range(A.shape[0])
    ]


def exch_cp(m, rho, size):
    cp = bindata.bincorr2commonprob(
        bincorr=np.array([[1.0, rho], [rho, 1.0]]), margprob=np.array([m, m])
    )[0, 1]
    M = np.full((size, size), cp)
    np.fill_diagonal(M, m)
    return M


CLIPPED = [
    0,
    0,
    # [#calls with rho<0, #calls where the requested rho<0 was infeasible and
    # was
    # clipped]
]


def exch_negative(m, rho, d, T, rng):
    """Exact exchangeable binary vectors (marginal m, pairwise corr rho<0).

    S = #ones is drawn from a mixture of Binomial(d,m) (rho=0) and the
    minimum-variance law on {floor(dm), floor(dm)+1}; both have mean dm, so
    Var(S) is linear in the mixing weight and is set to
    d m(1-m)(1+(d-1)rho). The S ones are then placed uniformly at random.
    If the requested variance is below the minimum achievable one (rho
    infeasible at this m), the most negative feasible rho is used.
    """
    from scipy.stats import binom

    mu = d * m
    k = int(np.floor(mu))
    f = mu - k
    Vmin = f * (1 - f)
    Vb = d * m * (1 - m)
    V = Vb * (1 + (d - 1) * rho)
    CLIPPED[0] += 1
    if V < Vmin:
        V = Vmin
        CLIPPED[1] += 1
    w = 1.0 if Vb <= Vmin else (Vb - V) / (Vb - Vmin)
    pS = (1 - w) * binom.pmf(np.arange(d + 1), d, m)
    pS[k] += w * (1 - f)
    if k + 1 <= d:
        pS[k + 1] += w * f
    S = rng.choice(d + 1, size=T, p=pS / pS.sum())
    ranks = (
        rng.random((T, d)).argsort(1).argsort(1)
    )  # random permutation rank of each coordinate
    return ranks < S[:, None]


def exch_sample(m, rho, size, T, rng):
    if rho == 0 or m <= 0 or m >= 1:
        return rng.random((T, size)) < m
    if rho < 0:
        return exch_negative(m, rho, size, T, rng)
    return bindata.rmvbin(
        N=T, commonprob=exch_cp(m, rho, size), margprob=m * np.ones(size)
    ).astype(bool)


def spontaneous(mode, K, n, x, rho, rng, T):
    """(T,K) bool: product i fails spontaneously (all its n suppliers fail)."""
    if mode == "correlated_all":
        return exch_sample(x, rho, n * K, T, rng).reshape(T, K, n).all(axis=2)
    if mode == "correlated_suppliers":
        return exch_sample(x, rho, n, T * K, rng).reshape(T, K, n).all(axis=2)
    if mode == "correlated_products":
        return exch_sample(x**n, rho, K, T, rng)
    raise ValueError(mode)


def pfun(anc, n, eps, x, rho, rng, T, mode):
    K = len(anc)
    sp = spontaneous(mode, K, n, x, rho, rng, T)
    F = np.zeros(T, int)
    for i in range(K):
        F += sp[:, anc[i]].any(1)
    return np.mean(F <= eps * K)


def mc_resilience(anc, n, eps, rho, mode, T=6000, seed=0):
    rng = np.random.default_rng(seed)
    K = len(anc)
    lb = 1 - 1.0 / K
    xs = np.linspace(0, 1, 100)
    lo, hi = 0, 99
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if pfun(anc, n, eps, xs[mid], rho, rng, T, mode) >= lb:
            lo = mid
        else:
            hi = mid - 1
    return xs[lo]


if __name__ == "__main__":
    np.random.seed(0)  # bindata.rmvbin uses the global NumPy RNG
    n = 10
    eps = 0.2
    t0 = time.time()
    modes = sys.argv[1:] or [
        "correlated_suppliers",
        "correlated_products",
        "correlated_all",
    ]
    old = pd.read_csv("results/results_correlation_msom_willems.csv")
    old = old[[c for c in old.columns if not c.startswith("Unnamed")]]
    rows = []
    for mode in modes:
        for idx in [1, 2, 3]:
            anc = ancestors(load_willems(idx))
            for rho in sorted(
                old[(old["mode"] == mode) & (old["Network ID"] == idx)].rho
            ):
                try:
                    R = mc_resilience(anc, n, eps, float(rho), mode)
                except Exception as ex:
                    print(
                        f"  infeasible {mode} #{idx} rho={rho}: {ex}",
                        flush=True,
                    )
                    R = np.nan
                rows.append(
                    {
                        "Network ID": idx,
                        "rho": float(rho),
                        "Resilience (MC)": R,
                        "mode": mode,
                    }
                )
            print(
                f"{mode} #{idx} done ({time.time() - t0:.0f}s); negative-rho "
                f"draws so far: {CLIPPED[0]}, clipped: {CLIPPED[1]}",
                flush=True,
            )
    new = pd.DataFrame(rows)
    out = pd.concat([new, old[~old["mode"].isin(modes)]], ignore_index=True)
    out.to_csv("results/results_correlation_msom_willems.csv", index=False)
    for mode in modes:
        print(mode)
        print(
            new[new["mode"] == mode]
            .pivot(index="rho", columns="Network ID", values="Resilience (MC)")
            .round(3)
            .to_string()
        )
    print("DONE")
