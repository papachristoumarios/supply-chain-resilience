import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)  # paths below are relative to the repository root
os.makedirs("output", exist_ok=True)
import sys

sys.path.insert(0, _ROOT)
import time

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spl

import resilience.core as core

eps, n = 0.2, 1
# All quantities are compared at the matched decoupling level y =
# 1/(max{m,mu}+1e-5)
# (m = max in-degree, mu = max out-degree), where Theorem 2 (Katz) is valid.
# Decoupling is
# modelled as per-edge retention w.p. y (as in resilience.core.estimate): a
# consumer with k failed inputs
# is hit w.p. 1-(1-y)^k. The reach lower bound uses the physical reach Delta
# (y-independent).


def resilience_from_sampler(sample_f, K, T=2000, seed=0, binary=False):
    if binary:
        # Common random draws couple all candidates monotonically; search the
        # same grid.
        grid = np.linspace(1e-3, 1.0, 200)
        left, right = -1, len(grid)
        while right - left > 1:
            mid = (left + right) // 2
            F = sample_f(grid[mid] ** n, np.random.default_rng(seed), T)
            passes = np.mean(F <= eps * K) >= 1 - 1.0 / K
            print(
                f"  x={grid[mid]:.6f}: "
                f"violations={np.count_nonzero(F > eps * K)}/{T}",
                flush=True,
            )
            if passes:
                left = mid
            else:
                right = mid
        return float(grid[left]) if left >= 0 else 0.0
    rng = np.random.default_rng(seed)
    conf = 1 - 1.0 / K
    best = 0.0
    for x in np.linspace(1e-3, 1.0, 200):
        F = sample_f(x**n, rng, T)
        if np.mean(F <= eps * K) >= conf:
            best = x
        else:
            break
    return best


def ymatch(m, mu):
    return 1.0 / (max(m, mu) + 1e-5)


def ub_struct(K, r):
    return min(
        (eps * K / max(r, 1) + np.sqrt(np.log(K) / (2 * max(r, 1))))
        ** (1 / n),
        1.0,
    )


# ---------------- Parallel pairs (reach = 2, resilient) ----------------
def net_parallel(P, label):
    K = 2 * P
    r = P
    Delta = 2
    y = ymatch(1, 1)

    def sample_f(u, rng, T):
        raw = rng.random((T, P)) < u
        fin = (rng.random((T, P)) < u) | (raw & (rng.random((T, P)) < y))
        return raw.sum(1) + fin.sum(1)

    katz_sum = P * (2 + y)  # beta: raws=1, finals=1+y
    return dict(
        Network=label,
        K=K,
        r=r,
        Delta=Delta,
        sample_f=sample_f,
        T1_UB=ub_struct(K, r),
        T2_LB=(eps / katz_sum) ** (1 / n),
    )


# ---------------- Two-tier (r raws + c goods, each good needs m raws)
# ----------------
def net_twotier(r, c, mm, label, seed=0):
    rng = np.random.default_rng(seed)
    K = r + c
    inp = np.array([rng.choice(r, size=mm, replace=False) for _ in range(c)])
    Mtx = sp.csr_matrix(
        (np.ones(c * mm), (np.repeat(np.arange(c), mm), inp.ravel())),
        shape=(c, r),
    ).astype(np.float32)
    A = sp.csr_matrix(
        (np.ones(c * mm), (r + np.repeat(np.arange(c), mm), inp.ravel())),
        shape=(K, K),
    )
    m = int(A.sum(1).max())
    mu = int(A.sum(0).max())
    y = ymatch(m, mu)

    def sample_f(u, rng2, T):
        raw = rng2.random((T, r)) < u
        cnt = raw.astype(np.float32) @ Mtx.T  # #failed raw inputs per good
        good = (rng2.random((T, c)) < u) | (
            rng2.random((T, c)) < (1 - (1 - y) ** cnt)
        )
        return raw.sum(1) + good.sum(1)

    Delta = int(1 + np.asarray(Mtx.sum(0)).ravel().max())
    beta = spl.spsolve((sp.eye(K) - y * A).tocsc(), np.ones(K))
    return dict(
        Network=label,
        K=K,
        r=r,
        Delta=Delta,
        sample_f=sample_f,
        T1_UB=ub_struct(K, r),
        T2_LB=float((eps / beta.sum()) ** (1 / n)),
    )


# ---------------- Multi-tier (w per tier, D tiers, edge prob p)
# ----------------
def net_multitier(w, D, p, label, seed=0, exact_reach=False):
    rng0 = np.random.default_rng(seed)
    K = w * D
    Es = [
        sp.csr_matrix((rng0.random((w, w)) < p).astype(np.float32))
        for _ in range(D - 1)
    ]
    rows, cols = [], []
    for d in range(D - 1):
        bs, as_ = Es[d].nonzero()
        rows.append((d + 1) * w + bs)
        cols.append(d * w + as_)
    A = sp.csr_matrix(
        (
            np.ones(sum(len(x) for x in rows)),
            (np.concatenate(rows), np.concatenate(cols)),
        ),
        shape=(K, K),
    )
    m = int(A.sum(1).max())
    mu = int(A.sum(0).max())
    y = ymatch(m, mu)

    def sample_f(u, rng, T):
        cur = rng.random((T, w)) < u
        Ftot = cur.sum(1).astype(np.int64)
        for d in range(1, D):
            cnt = cur.astype(np.float32) @ Es[d - 1].T
            cur = (rng.random((T, w)) < u) | (
                rng.random((T, w)) < (1 - (1 - y) ** cnt)
            )
            Ftot = Ftot + cur.sum(1)
        return Ftot

    indeg = np.asarray(A.sum(1)).ravel()
    r = int((indeg == 0).sum())
    if exact_reach:
        # Consecutive-tier edges permit exact downstream sets with only two
        # tiers
        # of integer bitsets in memory. Reverse numbering keeps early bitsets
        # small.
        downstream = [1 << (w - 1 - a) for a in range(w)]
        Delta = 1
        for d in range(D - 2, -1, -1):
            children = Es[d].tocsc()
            current = []
            for a in range(w):
                reach = 1 << (K - 1 - (d * w + a))
                for child in children.indices[
                    children.indptr[a] : children.indptr[a + 1]
                ]:
                    reach |= downstream[int(child)]
                Delta = max(Delta, reach.bit_count())
                current.append(reach)
            downstream = current
    else:
        G = nx.from_scipy_sparse_array(A.T, create_using=nx.DiGraph)
        src = np.where(indeg == 0)[0]
        samp = src[: min(len(src), 120)]
        Delta = int(max(len(nx.descendants(G, s)) + 1 for s in samp))
    beta = spl.spsolve((sp.eye(K) - y * A).tocsc(), np.ones(K))
    return dict(
        Network=label,
        K=K,
        r=r,
        Delta=Delta,
        sample_f=sample_f,
        T1_UB=ub_struct(K, r),
        T2_LB=float((eps / beta.sum()) ** (1 / n)),
    )


# ---------------- Willems (2008) empirical networks (small: use repo MC)
# ----------------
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


def net_willems(idx, label):
    A = load_willems(idx)
    K = A.shape[0]
    m = int(A.sum(1).max())
    mu = int(A.sum(0).max())
    y = ymatch(m, mu)
    G = nx.from_numpy_array((A.T > 0).astype(int), create_using=nx.DiGraph)
    Delta = int(max(len(nx.descendants(G, i)) + 1 for i in range(K)))
    r = int((A.sum(1) == 0).sum())
    beta = spl.spsolve((sp.eye(K) - y * sp.csr_matrix(A)).tocsc(), np.ones(K))
    mc = core.estimate_resilience(A, str(n), eps, 6000, y=y)
    return dict(
        Network=label,
        K=K,
        r=r,
        Delta=Delta,
        MCy=float(mc),
        T1_UB=ub_struct(K, r),
        T2_LB=float((eps / beta.sum()) ** (1 / n)),
    )


def add_mt_sup():
    """Add only MT-sup to the comparison cache; keep all other rows."""
    cache = "results/tightness_large_results.csv"
    existing = pd.read_csv(cache)
    started = time.time()
    d = net_multitier(2000, 50, 2.4 / 2000, "MT-sup", seed=2, exact_reach=True)
    print(
        f"MT-sup: K={d['K']}, r={d['r']}, exact Delta={d['Delta']}", flush=True
    )
    d["MCy"] = resilience_from_sampler(
        d.pop("sample_f"), d["K"], T=2000, binary=True
    )
    bracket = eps / d["Delta"] - np.sqrt(np.log(d["K"]) / (2 * d["K"]))
    d["T1_LB_slack"] = bracket ** (1 / n) if bracket > 0 else np.nan
    old = existing[existing.Network != "MT-sup"]
    pd.concat([old, pd.DataFrame([d])], ignore_index=True).to_csv(
        cache, index=False
    )
    print(f"Added {d} in {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    np.random.seed(
        0
    )  # resilience.core.estimate_resilience uses the global NumPy RNG
    if "--add-mt-sup" in sys.argv:
        add_mt_sup()
        sys.exit(0)
    # ============================ CROSS-VALIDATION (thinning vs repo,
    # decoupled) ============================
    mtv = net_multitier(6, 5, 0.25, "val", seed=4)
    # rebuild identical dense A for repo comparison
    rng0 = np.random.default_rng(4)
    w, D = 6, 5
    Es = [(rng0.random((w, w)) < 0.25) for _ in range(D - 1)]
    Ad = np.zeros((w * D, w * D))
    for d in range(D - 1):
        for b in range(w):
            for a in range(w):
                if Es[d][b, a]:
                    Ad[(d + 1) * w + b, d * w + a] = 1
    m_ = int(Ad.sum(1).max())
    mu_ = int(Ad.sum(0).max())
    yv = ymatch(m_, mu_)
    rv = resilience_from_sampler(mtv["sample_f"], mtv["K"], T=8000)
    rr = core.estimate_resilience(Ad, str(n), eps, 8000, y=yv)
    print(
        f"CROSS-VAL multitier K={w * D} y={yv:.3f}: thinning-sampler={rv:.3f} "
        f" repo={rr:.3f}\n"
    )

    # ============================ BUILD PANEL ============================
    specs = [
        lambda: net_parallel(50000, r"Par. pairs ($\Delta{=}2$)"),
        lambda: net_multitier(2000, 50, 0.4 / 2000, r"MT-sub", seed=2),
        lambda: net_multitier(
            2000, 50, 2.4 / 2000, r"MT-sup", seed=2, exact_reach=True
        ),
        lambda: net_twotier(25000, 75000, 3, r"Two-tier (fan 3)", seed=3),
        lambda: net_willems(10, "Willems #10"),
        lambda: net_willems(20, "Willems #20"),
        lambda: net_willems(30, "Willems #30"),
    ]
    rows = []
    for mk in specs:
        t0 = time.time()
        d = mk()
        if "sample_f" in d:
            d["MCy"] = resilience_from_sampler(
                d.pop("sample_f"), d["K"], T=2000
            )
        slack = np.sqrt(np.log(d["K"]) / (2 * d["K"]))
        brk = eps / d["Delta"] - slack
        d["T1_LB_slack"] = brk ** (1 / n) if brk > 0 else np.nan
        rows.append(d)
        t1_lb = d["T1_LB_slack"] if not np.isnan(d["T1_LB_slack"]) else 0
        print(
            f"{d['Network']:24s} K={d['K']:>7} Delta={d['Delta']:>6} "
            f"r={d['r']:>7} "
            f"MC={d['MCy']:.3f} T1_UB={d['T1_UB']:.3f} "
            f"T1_LB={t1_lb:.4f} T2={d['T2_LB']:.2e} "
            f"({time.time() - t0:.0f}s)"
        )
    pd.DataFrame(rows).to_csv(
        "results/tightness_large_results.csv", index=False
    )
    print("\nsaved results/tightness_large_results.csv")
