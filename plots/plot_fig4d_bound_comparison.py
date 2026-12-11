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

# Two-panel bound comparison (Figure 4(d)): synthetic large-K networks |
# empirical Willems networks.
# Network names are annotated vertically inside each panel instead of on the
# x-axis.
# The reach lower bound of Theorem 1 is shown only for the synthetic panel; on
# the small
# empirical networks it is vacuous (they are either fragile or too small), so
# it is omitted.
eps = 0.2
df = pd.read_csv("results/tightness_large_results.csv")
synth = ["MT-sub", "MT-sup", "Par. pairs ($\\Delta{=}2$)", "Two-tier (fan 3)"]
willems = ["Willems #10", "Willems #20", "Willems #30"]
short = {
    "Par. pairs ($\\Delta{=}2$)": "Two-tier\n" + r"($\Delta=2$, $r=50{,}000$)",
    "MT-sub": "MT-sub",
    "Two-tier (fan 3)": "Two-tier\n" + r"($\Delta=25$, $r=25{,}000$)",
    "MT-sup": "MT-sup",
    "Willems #10": "Network #10",
    "Willems #20": "Network #20",
    "Willems #30": "Network #30",
}

sns.set_theme()
plt.rc("font", size=19)
plt.rc("axes", titlesize=24)
plt.rc("axes", labelsize=28)
plt.rc("ytick", labelsize=19)
plt.rc("legend", fontsize=13)
plt.rc("lines", markersize=9, linewidth=0)
colors = sns.color_palette()
fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.2), sharey=True)


def panel(ax, names, title, show_t1l):
    d = df.set_index("Network").loc[names].reset_index()
    xs = np.arange(len(names))
    MC = d["MCy"].astype(float).values.copy()
    MC[MC <= 0] = np.nan  # fragile -> omit marker
    UB = np.minimum(d["T1_UB"].astype(float).values, 1.0)
    T2 = d["T2_LB"].astype(float).values
    T1L = (
        d["T1_LB_slack"].astype(float).values
        if show_t1l
        else np.full(len(names), np.nan)
    )
    T1L[T1L <= 0] = np.nan
    lo_arr = np.fmin(np.nan_to_num(T1L, nan=np.inf), T2)
    for x, lo, hi in zip(xs, lo_arr, UB):
        ax.plot(
            [x, x],
            [min(lo, hi), hi],
            color="gray",
            lw=1.2,
            alpha=0.5,
            zorder=1,
        )
    ax.scatter(
        xs, UB, marker="v", color=colors[3], label="Thm 1 upper", zorder=3
    )
    ax.scatter(
        xs, MC, marker="o", color="black", label="Monte Carlo", zorder=4
    )
    if show_t1l:
        ax.scatter(
            xs,
            T1L,
            marker="s",
            s=70,
            color=colors[0],
            edgecolor="white",
            linewidth=0.6,
            label="Thm 1 lower",
            zorder=5,
        )
    ax.scatter(
        xs, T2, marker="^", color=colors[2], label="Thm 2 lower", zorder=3
    )
    for x, lo, hi, name in zip(
        xs, lo_arr, UB, names
    ):  # name label left of each line, at its midpoint
        ymid = 10 ** ((np.log10(min(lo, hi)) + np.log10(hi)) / 2)
        multiline = "\n" in short[name]
        ax.text(
            x - (0.12 if multiline else 0.22),
            ymid,
            short[name],
            rotation=90,
            ha="right" if multiline else "center",
            va="center",
            fontsize=15,
            multialignment="center",
        )
    ax.set_yscale("log")
    ax.set_ylim(bottom=1e-7, top=3.0)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_xticks([])
    ax.set_title(title)


panel(axes[0], synth, title=r"Synthetic networks (large $K$)", show_t1l=True)
panel(
    axes[1], willems, title=r"Empirical networks (small $K$)", show_t1l=False
)
axes[0].set_ylabel(r"$R_G(\varepsilon)$")
axes[0].legend(
    loc="lower center",
    bbox_to_anchor=(1.05, 1.06),
    ncol=4,
    framealpha=0.9,
    columnspacing=0.9,
    handletextpad=0.2,
    fontsize=13,
)
plt.savefig("output/resilience_bound_comparison.pdf", bbox_inches="tight")
print("saved resilience_bound_comparison.pdf")
