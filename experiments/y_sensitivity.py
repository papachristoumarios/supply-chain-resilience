import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)  # paths below are relative to the repository root
os.makedirs("output", exist_ok=True)
import networkx as nx
import numpy as np
import pandas as pd

# Convention (matches the manuscript, Sec. 2): A[i,j] = 1 iff there is an edge
# i -> j,
# i.e. product j requires product i as an input (supplier -> customer). For the
# Willems data this is sourceStage -> destinationStage (Part -> Manuf ->
# Retail).
#   inputs of j    = nonzeros of column j       (in-neighbours)
#   m  (sourcing requirement) = max in-degree  = max column sum
#   mu (sourcing influence)   = max out-degree = max row sum
#   r  (raw products)         = #nodes with in-degree 0
# Failures propagate downstream along A (topological order of A itself).


def rbar_y(A, n, y, eps_grid, T=1200, x_grid=None, seed=0):
    rng = np.random.default_rng(seed)
    K = A.shape[0]
    Af = np.asarray(A) > 0
    G = nx.from_numpy_array(Af.astype(int), create_using=nx.DiGraph)
    topo = list(nx.topological_sort(G))
    inputs = [np.where(Af[:, j])[0] for j in range(K)]
    if x_grid is None:
        x_grid = np.linspace(1e-3, 1.0, 50)
    conf = 1 - 1.0 / K
    bestR = np.zeros(len(eps_grid))
    for x in x_grid:
        u = x**n
        B = rng.random((T, K)) < u
        Z = np.ones((T, K), bool)
        for i in topo:
            zi = ~B[:, i]
            inp = inputs[i]
            if len(inp):
                E = rng.random((T, len(inp))) < y
                zi = zi & ~(E & ~Z[:, inp]).any(1)
            Z[:, i] = zi
        F = K - Z.sum(1)
        for e, eps in enumerate(eps_grid):
            if np.mean(F <= eps * K) >= conf:
                bestR[e] = x
    return bestR.mean()


# REI proxy (Prop. rei_katz, n=1): max_i [(I - yA)^{-1} 1]_i, Katz centrality
# on the reverse network G^R.
def maxkatz(A, y):
    return float(
        np.max(
            np.linalg.inv(np.eye(A.shape[0]) - y * A)
            @ np.ones((A.shape[0], 1))
        )
    )


def load_willems(idx):
    df = pd.read_excel(
        "data/msom-willems.xls",
        sheet_name=f"{'0' if idx < 10 else ''}{idx}_LL",
    )
    G = nx.from_pandas_edgelist(
        df, "sourceStage", "destinationStage", create_using=nx.DiGraph
    )
    return nx.to_numpy_array(G).astype(float)


if __name__ == "__main__":
    n = 1
    eps_grid = np.linspace(0.05, 0.95, 10)
    CS = [0.25, 0.5, 0.75, 1.0]
    nets = {}
    for idx in range(1, 39):
        try:
            nets[idx] = load_willems(idx)
        except Exception as ex:
            print(f"skip {idx}: {ex}", flush=True)
    print(
        f"loaded {len(nets)} networks, sizes:",
        sorted(A.shape[0] for A in nets.values()),
        flush=True,
    )
    rows = []
    for ci, c in enumerate(CS):
        for idx, A in nets.items():
            K = A.shape[0]
            indeg = A.sum(0)
            outdeg = A.sum(1)
            r = max(int((indeg == 0).sum()), 1)
            m = max(indeg.max(), 1)
            mu = outdeg.max()
            yf = 1.0 / (1e-5 + max(m, mu))
            y = c * yf
            Rb = rbar_y(A, n, y, eps_grid)
            rei = maxkatz(A, y)
            rows.append(
                dict(c=c, idx=idx, K=K, r=r, m=m, mu=mu, Rbar=Rb, REI=rei)
            )
            pd.DataFrame(rows).to_csv(
                "results/y_sensitivity_raw.csv", index=False
            )
        print(f"done c={c}", flush=True)
    print("ALL DONE", flush=True)
