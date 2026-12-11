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

# Re-plot the buffer-investment panel (Figure 5(a)) from the cached sweep, with
# the top
# axis fonts enlarged to match the bottom x-axis.
eps = 0.2
df = pd.read_csv("results/buffer_investment_results.csv")
# (name, mu) for the critical-coverage stars; order/labels as in
# experiments/buffer_investment.py
nets = [
    ("Multi-tier sub", 0.6),
    ("Multi-tier sup", 2.4),
    ("Willems #10", 27),
    ("Willems #20", 29),
    ("Willems #30", 2),
]
short = {
    "Multi-tier sub": "MT-sub",
    "Multi-tier sup": "MT-sup",
    "Willems #10": "#10",
    "Willems #20": "#20",
    "Willems #30": "#30",
}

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
dtar = 0.075  # target resilience delta_target
ax.axhline(
    dtar, color="0.35", ls=(0, (5, 3)), lw=1.5, zorder=2, label="target"
)
for k, (name, mu) in enumerate(nets):
    d = df[df.net == name].sort_values("gamma")
    g = d.gamma.values
    R = d.R.values
    ax.plot(g, R, "o-", color=colors[k], label=short.get(name, name))
    # gamma_target: smallest excess inventory at which resilience reaches the
    # target delta_target
    gt = (
        0.0
        if R[0] >= dtar
        else next(
            (
                np.interp(dtar, [R[i - 1], R[i]], [g[i - 1], g[i]])
                for i in range(1, len(g))
                if R[i - 1] < dtar <= R[i]
            ),
            None,
        )
    )
    if gt is not None:
        ax.plot(
            [gt],
            [dtar],
            marker="*",
            ms=20,
            color=colors[k],
            mec="black",
            mew=0.9,
            zorder=6,
            ls="none",
        )
ax.set_xlabel(r"Inventory coverage $\gamma$")
ax.set_ylabel(r"$\hat R_G(\varepsilon)$")
ax.set_ylim(0, 0.205)
ax.set_xlim(-0.02, 1.0)
ax.legend(
    loc="upper center",
    ncol=3,
    columnspacing=0.9,
    handletextpad=0.35,
    borderpad=0.3,
    framealpha=0.9,
)
sec = ax.secondary_xaxis("top", functions=(lambda g: 1 - g, lambda y: 1 - y))
sec.set_xticks([1.0, 0.8, 0.6, 0.4, 0.2, 0.05])
sec.set_xlabel(r"Target structural decoupling", fontsize=24)
sec.tick_params(labelsize=16)
ax.set_box_aspect(1)
plt.savefig("output/resilience_buffer_investment.pdf", bbox_inches="tight")
print("saved resilience_buffer_investment.pdf")
