import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)  # paths below are relative to the repository root
os.makedirs("output", exist_ok=True)
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Re-plot the Pareto-sourcing panel (Figure 5(b)) from the cached sweep, with
# the top
# axis fonts enlarged to match the bottom x-axis.
df = pd.read_csv("results/pareto_suppliers_results.csv")
order = [
    "Multi-tier sub",
    "Multi-tier sup",
    "Willems #10",
    "Willems #20",
    "Willems #30",
]
short = {
    "Multi-tier sub": "MT-sub",
    "Multi-tier sup": "MT-sup",
    "Willems #10": "#10",
    "Willems #20": "#20",
    "Willems #30": "#30",
}
alphas = np.array(sorted(df.alpha.unique()))

sns.set_theme()
plt.rc("font", size=19)
plt.rc("axes", titlesize=21)
plt.rc("axes", labelsize=28)
plt.rc("xtick", labelsize=16)
plt.rc("ytick", labelsize=18)
plt.rc("legend", fontsize=15)
plt.rc("lines", markersize=7, linewidth=2.2)
colors = sns.color_palette()
fig, ax = plt.subplots(figsize=(5.4, 5.0))
for k, name in enumerate(order):
    d = df[df.net == name].sort_values("alpha")
    ax.plot(d.alpha, d.R, "o-", color=colors[k], label=short[name])
ax.set_xlabel(r"Pareto exponent $\alpha$")
ax.set_ylabel(r"$\hat R_G(\varepsilon)$")
ax.set_ylim(0, None)
ax.set_xlim(alphas.min() - 0.05, alphas.max() + 0.05)
ax.legend(
    loc="upper right",
    ncol=2,
    columnspacing=0.9,
    handletextpad=0.35,
    borderpad=0.3,
    framealpha=0.9,
)


def f2s(a):
    return 1 - 2.0 ** (-np.clip(a, 1e-6, None))


def s2f(f):
    return -np.log2(1 - np.clip(f, 1e-6, 1 - 1e-9))


sec = ax.secondary_xaxis("top", functions=(f2s, s2f))
sec.set_xticks([0.3, 0.5, 0.7, 0.9, 0.95])
sec.set_xlabel(r"Fraction single-sourced", fontsize=24)
sec.tick_params(labelsize=16)
ax.set_box_aspect(1)
plt.savefig("output/resilience_pareto_suppliers.pdf", bbox_inches="tight")
print("saved resilience_pareto_suppliers.pdf")
