import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)  # paths below are relative to the repository root
os.makedirs("output", exist_ok=True)
import matplotlib
import numpy as np
import pandas as pd

import resilience.core as core

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from resilience.yaware import mc_resilience_y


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


eps, n = 0.2, 1
# Two Figure-3-style multi-tier configs (small, fixed width): one strongly
# supercritical (fragile@y=1), one subcritical (resilient)
configs = [
    ("Fragile config ($pw=2.4$)", multitier(8, 10, 0.30, 2), 0.30 * 8),
    ("Resilient config ($pw=0.6$)", multitier(4, 20, 0.15, 2), 0.15 * 4),
]
ys = np.round(np.linspace(0.05, 1.0, 20), 3)
rows = []
for name, A, pw in configs:
    ystar = -np.log(1 - eps) / eps / pw  # lambda_eps/(pr), Theorem EC.7
    for y in ys:
        # one fixed set of 100,000 scenarios (seed 0) for every y
        R = mc_resilience_y(A, n, eps, y=y)
        rows.append(dict(config=name, y=y, R=R, ystar=ystar, pw=pw))
df = pd.DataFrame(rows)
df.to_csv("results/y_calibration_results.csv", index=False)
print(df.pivot(index="y", columns="config", values="R").round(3).to_string())
for name, A, pw in configs:
    print(
        f"{name}: pw={pw:.2f}, critical "
        f"y*=lambda_eps/pw={-np.log(1 - eps) / eps / pw:.3f}"
    )

# figure
sns.set_theme()
plt.rc("font", size=core.SMALL_SIZE)
plt.rc("axes", titlesize=core.SMALL_SIZE)
plt.rc("axes", labelsize=core.MEDIUM_SIZE)
plt.rc("xtick", labelsize=core.SMALL_SIZE)
plt.rc("ytick", labelsize=core.SMALL_SIZE)
plt.rc("legend", fontsize=0.85 * core.SMALL_SIZE)
plt.figure(figsize=(core.FIGSIZE, core.FIGSIZE))
colors = sns.color_palette()
for k, (name, A, pw) in enumerate(configs):
    d = df[df.config == name]
    plt.plot(d.y, d.R, marker="o", color=colors[k], label=name)
    ystar = -np.log(1 - eps) / eps / pw  # lambda_eps/(pr)
    if ystar <= 1:
        plt.axvline(ystar, ls="--", color=colors[k], alpha=0.7)
plt.xlabel("Edge-retention $y$")
plt.ylabel(r"$\hat R_G(\varepsilon)$")
plt.title("Resilience vs. decoupling")
plt.ylim(bottom=0)
plt.legend()
plt.savefig("output/resilience_vs_y.pdf", bbox_inches="tight")
print("saved resilience_vs_y.pdf")
