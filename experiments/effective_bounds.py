import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)  # paths below are relative to the repository root
os.makedirs("output", exist_ok=True)
from math import comb

import numpy as np
import pandas as pd

# Same model/seed as archive/make_eff_plot.py so the panel matches the
# standalone figure.
R = 1000
C = 1000
K = R + C
n = 3
eps = 0.2
Delta = 2.0


def u_within(x, n, rho):
    z = x**n
    for j in range(2, n + 1):
        z += comb(n, j) * rho * (1 - x) ** (j / 2) * x ** (n - j / 2)
    return float(np.clip(z, 0, 1))


def mc_resilience(rho, T=6000, seed=0):
    rng = np.random.default_rng(seed)
    conf = 1 - 1.0 / K
    best = 0.0
    for x in np.linspace(0.005, 1.0, 200):
        u = u_within(x, n, rho)
        B = rng.random((T, K)) < u
        raws = B[:, :R]
        gs = B[:, R:]
        gf = gs | raws | np.roll(raws, -1, axis=1)
        F = raws.sum(1) + gf.sum(1)
        if np.mean(F <= eps * K) >= conf:
            best = x
        else:
            break
    return best


rhos = np.round(np.arange(-0.10, 0.1001, 0.02), 3)
Rg = np.array([mc_resilience(r) for r in rhos])
lam = np.array([u_within(x, n, r) / x**n for x, r in zip(Rg, rhos)])
sl_lo = np.sqrt(np.log(K) / (2 * K))
sl_hi = np.sqrt(np.log(K) / (2 * R))
rp = R * lam
Dp = Delta * lam
upper = np.minimum((np.clip(eps * K / rp + sl_hi, 0, None)) ** (1 / n), 1)
lower = (np.clip(eps / Dp - sl_lo, 0, None)) ** (1 / n)
pd.DataFrame({"rho": rhos, "Rg": Rg, "lower": lower, "upper": upper}).to_csv(
    "results/effective_bounds_data.csv", index=False
)
print("cached effective_bounds_data.csv")
print(np.c_[rhos, Rg, lower, upper])
