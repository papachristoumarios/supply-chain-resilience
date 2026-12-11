import networkx as nx
import numpy as np

import resilience.core as core


def mc_resilience_y(A, n, eps, y=1.0, T=4000, grid=None, seed=0):
    """Fast Monte Carlo estimate of R_G(eps; y) for a DAG.

    A[i,j] = 1 iff i requires j. Each edge is retained w.p. y per trial.
    """
    rng = np.random.default_rng(seed)
    K = A.shape[0]
    Af = np.asarray(A) > 0
    G = nx.from_numpy_array(
        (Af.T).astype(int), create_using=nx.DiGraph
    )  # flow j->i
    topo = list(nx.topological_sort(G))  # process inputs before consumers
    inputs = [np.where(Af[i])[0] for i in range(K)]  # j's that i requires
    if grid is None:
        grid = np.linspace(1e-4, 1.0, 200)
    conf = 1 - 1.0 / K
    best = 0.0
    for x in grid:
        u = x**n
        B = rng.random((T, K)) < u  # spontaneous down
        Z = np.ones((T, K), dtype=bool)
        for i in topo:
            zi = ~B[:, i]
            inp = inputs[i]
            if len(inp):
                # edge j->i retained wp y (per trial, per edge); i needs all
                # retained inputs up
                E = rng.random((T, len(inp))) < y
                ok = ~(E & ~Z[:, inp]).any(1)  # no retained input failed
                zi = zi & ok
            Z[:, i] = zi
        F = K - Z.sum(1)
        if np.mean(F <= eps * K) >= conf:
            best = x
        else:
            break
    return best


# validate y=1 against repo, and y<1 against repo estimate
def two_tier(r, c, m, s=0):
    rng = np.random.default_rng(s)
    K = r + c
    A = np.zeros((K, K))
    for j in range(c):
        for i in rng.choice(r, min(m, r), replace=False):
            A[r + j, i] = 1
    return A


A = two_tier(6, 30, 2, 3)
for yy in [1.0, 0.3]:
    f = mc_resilience_y(A, 1, 0.2, y=yy, T=8000)
    r = core.estimate_resilience(A, "1", 0.2, 8000, y=yy)
    print(f"validate y={yy}: fast={f:.3f} repo={r:.3f}")
