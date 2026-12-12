import networkx as nx
import numpy as np

import resilience.core as core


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


# validate y=1 against repo, and y<1 against repo estimate
def two_tier(r, c, m, s=0):
    rng = np.random.default_rng(s)
    K = r + c
    A = np.zeros((K, K))
    for j in range(c):
        for i in rng.choice(r, min(m, r), replace=False):
            A[r + j, i] = 1
    return A


if __name__ == "__main__":
    A = two_tier(6, 30, 2, 3)
    for yy in [1.0, 0.3]:
        f = mc_resilience_y(A, 1, 0.2, y=yy)
        r = core.estimate_resilience(A, "1", 0.2, 8000, y=yy)
        print(f"validate y={yy}: fast={f:.3f} repo={r:.3f}")
