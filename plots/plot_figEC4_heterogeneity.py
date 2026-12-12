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


def big():
    sns.set_theme()
    plt.rc("font", size=19)
    plt.rc("axes", titlesize=21)
    plt.rc("axes", labelsize=25)
    plt.rc("xtick", labelsize=19)
    plt.rc("ytick", labelsize=19)
    plt.rc("legend", fontsize=17)
    plt.rc("lines", markersize=8, linewidth=2.2)


FS = core.FIGSIZE
colors = sns.color_palette()

# Figure EC.4 (a)/(b): heterogeneity panels, re-plotted from
# results/heterogeneity_results.csv

dh = pd.read_csv("results/heterogeneity_results.csv")
short = {
    "Multi-tier (w=4,D=20,p=.15)": "Multi-tier",
    "Willems \\#10": "Network #10",
}
nets = list(short)
big()
plt.figure(figsize=(FS, FS))
for name in nets:
    d = dh[(dh.net == name) & (dh.kind == "homogeneous")]
    plt.plot(d.nbar, d.R, "o-", label=short[name])
plt.xlabel("Suppliers/product $n$")
plt.ylabel(r"$\hat R_G(\varepsilon)$")
plt.title("Homogeneous multi-sourcing")
plt.legend()
plt.savefig("output/resilience_heterogeneity_a.pdf", bbox_inches="tight")
big()
plt.figure(figsize=(FS, FS))
for name in nets:
    h = dh[(dh.net == name) & (dh.kind == "hetero(mean=4)")]
    (line,) = plt.plot(h.q, h.R, "s-", label=short[name])
    # 95% CI for the mean over random choices of single-sourced products
    plt.fill_between(
        h.q, h.R_ci_lo, h.R_ci_hi, color=line.get_color(), alpha=0.25, lw=0
    )
plt.xlabel("Frac. single-sourced")
plt.ylabel(r"$\hat R_G(\varepsilon)$")
plt.title(r"Bottlenecks ($n=4$)")
plt.legend()
plt.savefig("output/resilience_heterogeneity_b.pdf", bbox_inches="tight")
print(
    "saved output/resilience_heterogeneity_a.pdf and "
    "output/resilience_heterogeneity_b.pdf (Figure EC.4)"
)
