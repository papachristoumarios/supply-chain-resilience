"""Raw products, downstream reach and resilience on the Willems networks.

Uses the physical Willems (2008) networks (y = 1). For each of the 38
networks: average resilience Rbar(y=1) with the same estimator and grids as
Table EC.4 (experiments/y_sensitivity.rbar_y: n = 1, 50 failure
probabilities, 1,200 scenarios, 10 tolerances in [0.05, 0.95], confidence
1 - 1/K), the independent-failure benchmark Rbar_ind(K) (same grids and
criterion, F ~ Bin(K, x), no network), and the structural variables
    K, r (#products with no inputs),
    Delta (max downstream reach, incl. the product itself).
Orientation follows the manuscript: A[i,j] = 1 iff product j requires
product i.

Regressions (OLS, HC1 robust SEs):
    (1) log Rbar ~ log(r/K)
    (2) log Rbar ~ log K + log(r/K)
    (3) log Rbar ~ log K + log(r/K) + log(Delta/K)
    (4) log(Rbar / Rbar_ind) ~ log K + log(r/K) + log(Delta/K)
        (removes the finite-K concentration effect)
    REI: log REI(y_max) ~ log m + log K + log Rbar(y_max),
        from results/y_sensitivity_raw.csv at c = 1
The manuscript's main regression table uses (3), (4) and REI; the y-sweep is
in the e-companion. Results are cached in results/raw_products_results.csv;
delete it to force a rerun.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)  # paths below are relative to the repository root
os.makedirs("output", exist_ok=True)
sys.path.insert(0, os.path.join(_ROOT, "experiments"))
from multiprocessing import Pool

import networkx as nx
import numpy as np
import pandas as pd
import statsmodels.api as sm
import y_sensitivity as ys
from scipy.stats import binom

EPS_GRID = np.linspace(0.05, 0.95, 10)
X_GRID = np.linspace(1e-3, 1.0, 50)
CACHE = "results/raw_products_results.csv"


def rbar_independent(K):
    best = np.zeros(len(EPS_GRID))
    for x in X_GRID:
        for e, eps in enumerate(EPS_GRID):
            if binom.cdf(np.floor(eps * K + 1e-9), K, x) >= 1 - 1.0 / K:
                best[e] = x
    return best.mean()


def network_row(idx):
    A = ys.load_willems(idx)
    K = A.shape[0]
    G = nx.from_numpy_array((A > 0).astype(int), create_using=nx.DiGraph)
    reach = np.array([1 + len(nx.descendants(G, i)) for i in range(K)])
    return dict(
        idx=idx,
        K=K,
        r=int((A.sum(0) == 0).sum()),
        Delta=int(reach.max()),
        m=int(max(A.sum(0).max(), 1)),
        mu=int(A.sum(1).max()),
        Rbar=ys.rbar_y(A, 1, 1.0, EPS_GRID),
        Rbar_ind=rbar_independent(K),
    )


def stars(p):
    return (
        "^{***}"
        if p < 0.01
        else "^{**}"
        if p < 0.05
        else "^{*}"
        if p < 0.1
        else ""
    )


if __name__ == "__main__":
    if os.path.exists(CACHE):
        d = pd.read_csv(CACHE)
    else:
        with Pool(
            min(10, os.cpu_count())
        ) as p:  # largest networks first for load balance
            rows = p.map(network_row, list(range(38, 0, -1)), chunksize=1)
        d = pd.DataFrame(rows).sort_values("idx")
        d.to_csv(CACHE, index=False)
    X = pd.DataFrame(
        {
            "log K": np.log(d.K),
            "log(r/K)": np.log(d.r / d.K),
            "log(Delta/K)": np.log(d.Delta / d.K),
        }
    )
    specs = [
        ("log Rbar", np.log(d.Rbar), ["log(r/K)"]),
        ("log Rbar", np.log(d.Rbar), ["log K", "log(r/K)"]),
        ("log Rbar", np.log(d.Rbar), ["log K", "log(r/K)", "log(Delta/K)"]),
        (
            "log Rbar/Rbar_ind",
            np.log(d.Rbar / d.Rbar_ind),
            ["log K", "log(r/K)", "log(Delta/K)"],
        ),
    ]
    fits = [
        sm.OLS(yv, sm.add_constant(X[cols])).fit(cov_type="HC1")
        for _, yv, cols in specs
    ]
    for k, ((name, _, cols), f) in enumerate(zip(specs, fits), 1):
        print(
            f"({k}) {name} ~ {' + '.join(cols)}: N={int(f.nobs)} "
            f"R2={f.rsquared:.3f}  "
            + "  ".join(
                f"{c}={f.params[c]:.3f} (se {f.bse[c]:.3f}, "
                f"p={f.pvalues[c]:.2g})"
                for c in cols
            )
        )
    print(
        f"\nRbar/Rbar_ind: mean={(d.Rbar / d.Rbar_ind).mean():.3f}, range "
        f"[{(d.Rbar / d.Rbar_ind).min():.3f}, "
        f"{(d.Rbar / d.Rbar_ind).max():.3f}]"
    )
    print(
        "corr(log r/K, log Delta/K) = "
        f"{np.corrcoef(X['log(r/K)'], X['log(Delta/K)'])[0, 1]:.2f}"
    )
    # REI column (column (3) of Table 1): Table EC.4 data
    # (results/y_sensitivity_raw.csv) at y = y_max (c = 1)
    t = pd.read_csv("results/y_sensitivity_raw.csv")
    t = t[t.c == 1.0]
    XR = pd.DataFrame(
        {
            "log m": np.log(t.m),
            "log K": np.log(t.K),
            "log Rbar(y_max)": np.log(t.Rbar),
        }
    )
    rei = sm.OLS(np.log(t.REI), sm.add_constant(XR)).fit(cov_type="HC1")
    print(
        "REI: log REI(y_max) ~ log m + log K + log Rbar(y_max): N=%d R2=%.3f  "
        % (rei.nobs, rei.rsquared)
        + "  ".join(
            f"{c}={rei.params[c]:.3f} (se {rei.bse[c]:.3f}, "
            f"p={rei.pvalues[c]:.2g})"
            for c in XR.columns
        )
    )
    # LaTeX body for the main regression table: columns (1) = spec (3), (2) =
    # spec (4), (3) = REI
    print(
        "\n% LaTeX rows: columns (1) log Rbar(1), (2) log Rbar(1)/Rbar_ind, "
        "(3) log REI(y_max)"
    )
    cols3 = [fits[2], fits[3], rei]
    for lab, c in [
        ("$\\log (r/K)$", "log(r/K)"),
        ("$\\log (\\Delta/K)$", "log(Delta/K)"),
        ("$\\log m$", "log m"),
        ("$\\log \\bar R_{\\cG}(y_{\\max})$", "log Rbar(y_max)"),
        ("$\\log K$", "log K"),
    ]:
        print(
            lab
            + " & "
            + " & ".join(
                f"${f.params[c]:.3f}{stars(f.pvalues[c])}$"
                if c in f.params
                else ""
                for f in cols3
            )
            + r" \\"
        )
    print(
        "$R^2$ & " + " & ".join(f"${f.rsquared:.2f}$" for f in cols3) + r" \\"
    )
