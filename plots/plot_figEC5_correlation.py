import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)  # paths below are relative to the repository root
os.makedirs("output", exist_ok=True)
import matplotlib
import pandas as pd

import resilience.core as core

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("results/results_correlation_msom_willems.csv")
# panel (d): effective-parameter bounds (see experiments/effective_bounds.py)
eb = pd.read_csv("results/effective_bounds_data.csv")
sns.set_theme()
plt.rc("font", size=19)
plt.rc("axes", titlesize=24)
plt.rc("axes", labelsize=28)
plt.rc("xtick", labelsize=19)
plt.rc("ytick", labelsize=19)
plt.rc("legend", fontsize=17)
plt.rc("lines", markersize=8, linewidth=2.4)
modes = ["correlated_suppliers", "correlated_products", "correlated_all"]
titles = {
    "correlated_suppliers": "Correlated suppliers",
    "correlated_products": "Correlated products",
    "correlated_all": "All correlated",
}
fig, ax = plt.subplots(1, 4, figsize=(4 * core.FIGSIZE, core.FIGSIZE))
ymin, ymax = df["Resilience (MC)"].min(), df["Resilience (MC)"].max()
for i, mode in enumerate(modes):
    d = df[df["mode"] == mode]
    for nid in sorted(d["Network ID"].unique()):
        dd = d[d["Network ID"] == nid].sort_values("rho")
        ax[i].plot(
            dd["rho"], dd["Resilience (MC)"], "o-", label=f"#{int(nid)}"
        )
    ax[i].set_title(titles[mode])
    ax[i].set_xlabel(r"$\rho$")
    ax[i].set_ylim(ymin - 0.02, ymax + 0.03)
    rmin = d["rho"].min()
    if rmin < 0:
        ax[i].axvspan(rmin - 0.005, 0, color="gray", alpha=0.12)
    ax[i].axvline(0, color="gray", ls=":", lw=1.5)
ax[0].set_ylabel(r"$\hat R_G(\varepsilon)$")
ax[2].legend(title="Network")
# panel (d): effective-parameter bounds bracketing MC resilience on a synthetic
# resilient network
c = sns.color_palette()
ax[3].axvspan(eb["rho"].min() - 0.008, 0, color="gray", alpha=0.12)
ax[3].axvline(0, color="gray", ls=":", lw=1.5)
ax[3].fill_between(
    eb["rho"], eb["lower"], eb["upper"], color=c[0], alpha=0.12, zorder=1
)
ax[3].plot(
    eb["rho"], eb["upper"], "-", color=c[3], lw=2.4, label="Upper bound"
)
ax[3].plot(
    eb["rho"], eb["lower"], "-", color=c[0], lw=2.4, label="Lower bound"
)
ax[3].plot(
    eb["rho"],
    eb["Rg"],
    "o",
    color="black",
    ms=7,
    zorder=5,
    label=r"Monte Carlo",
)
ax[3].set_title("Effective bounds")
ax[3].set_xlabel(r"$\rho$")
ax[3].set_ylim(0, 1)
ax[3].legend(loc="lower left", fontsize=14, framealpha=0.92)
for a in ax:
    a.set_box_aspect(1)
plt.tight_layout()
plt.savefig("output/results_correlation_msom_willems.pdf", bbox_inches="tight")
print("saved output/results_correlation_msom_willems.pdf (Figure EC.5)")
