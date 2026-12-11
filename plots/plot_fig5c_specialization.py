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

# Re-plot the specialization panel (Figure 5(c)) from the cached sweep, adding
# a top axis
# for the Ellison-Glaeser dartboard index gamma = phi^2 (exact for this
# construction).
df = pd.read_csv("results/specialization_results.csv")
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

sns.set_theme()
plt.rc("font", size=19)
plt.rc("axes", titlesize=20)
plt.rc("axes", labelsize=28)
plt.rc("xtick", labelsize=15)
plt.rc("ytick", labelsize=17)
plt.rc("legend", fontsize=12.5)
plt.rc("lines", markersize=6.5, linewidth=2.0)
colors = sns.color_palette()
fig, ax = plt.subplots(figsize=(5.4, 5.0))
for k, name in enumerate(order):
    d = df[df.net == name].sort_values("phi")
    ax.plot(d.phi, d.R_regional, "o-", color=colors[k], label=short[name])
    ax.axhline(
        d.R_independent.iloc[0],
        ls=(0, (4, 3)),
        color=colors[k],
        lw=1.3,
        alpha=0.55,
    )
ax.plot([], [], color="0.4", lw=1.6, label="regional")
ax.plot([], [], ls=(0, (4, 3)), color="0.4", lw=1.4, label="independent")
ax.set_xlabel(r"Specialization $\varphi$")
ax.set_ylabel(r"$\hat R_G(\varepsilon)$")
ax.set_ylim(0, None)
ax.set_xlim(-0.03, 1.03)
ax.legend(
    loc="upper right",
    ncol=2,
    columnspacing=0.8,
    handletextpad=0.35,
    borderpad=0.3,
    framealpha=0.9,
)


def p2g(p):
    return np.clip(p, 0, None) ** 2


def g2p(g):
    return np.sqrt(np.clip(g, 0, None))


sec = ax.secondary_xaxis("top", functions=(p2g, g2p))
sec.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
sec.set_xlabel(r"Dartboard index $\varphi^2$", fontsize=24)
sec.tick_params(labelsize=15)
ax.set_box_aspect(1)
plt.savefig("output/resilience_specialization.pdf", bbox_inches="tight")
print("saved resilience_specialization.pdf")
