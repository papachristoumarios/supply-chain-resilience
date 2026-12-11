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

df = pd.read_csv("results/y_calibration_results.csv")
sns.set_theme()
plt.rc("font", size=19)
plt.rc("axes", titlesize=24)
plt.rc("axes", labelsize=28)
plt.rc("xtick", labelsize=19)
plt.rc("ytick", labelsize=19)
plt.rc("legend", fontsize=17)
plt.rc("lines", markersize=8, linewidth=2.4)
colors = sns.color_palette()
configs = [
    ("Fragile config ($pw=2.4$)", "MT-sup"),
    ("Resilient config ($pw=0.6$)", "MT-sub"),
]
plt.figure(figsize=(core.FIGSIZE, core.FIGSIZE))
for k, (cfg, lab) in enumerate(configs):
    d = df[df.config == cfg].sort_values("y")
    plt.plot(d.y, d.R, "o-", color=colors[k], label=lab)
    # critical decoupling y* = lambda_eps/(pr), lambda_eps = -log(1-eps)/eps
    # (Theorem EC.7), eps = 0.2
    ystar = -np.log(1 - 0.2) / 0.2 / float(d.pw.iloc[0])
    if ystar <= 1:
        plt.axvline(ystar, ls="--", color=colors[k], alpha=0.7)
plt.xlabel(r"Structural decoupling $y$")
plt.ylabel(r"$\hat R_G(\varepsilon)$")
plt.title("Effect of decoupling")
plt.ylim(bottom=0)
plt.legend()
plt.gca().set_box_aspect(1)
plt.savefig("output/resilience_vs_y.pdf", bbox_inches="tight")
print("saved resilience_vs_y.pdf")
