"""Build the anonymized reproducibility package from code/ (source files are not modified)."""
import os, re, shutil, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "code")
DST = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "reproducibility_package")

# source file -> package file
CODE = {
    # library
    "main.py": "resilience.py",
    "r2_yaware.py": "yaware.py",
    # simulations (write *_results.csv caches; some also write a draft PDF that the plot_* scripts overwrite)
    "r2_tightness_large.py": "tightness_large.py",
    "r2_y_calibration.py": "y_calibration.py",
    "r2_buffer_investment.py": "buffer_investment.py",
    "r2_pareto_suppliers.py": "pareto_suppliers.py",
    "r2_specialization.py": "specialization.py",
    "r2_heterogeneity.py": "heterogeneity.py",
    "compute_c.py": "correlation.py",
    "compute_eff_bounds.py": "effective_bounds.py",
    "r2_y_sensitivity.py": "y_sensitivity.py",
    # figures / tables
    "regen_fig8.py": "fig4ab_tiers_and_tolerance.py",
    "regen_fig6a.py": "plot_fig4c_y_calibration.py",
    "regen_fig5d_boundcmp.py": "plot_fig4d_bound_comparison.py",
    "regen_fig6c_buffer.py": "plot_fig5a_buffer_investment.py",
    "regen_fig6d_pareto.py": "plot_fig5b_pareto_suppliers.py",
    "regen_fig6e_specialization.py": "plot_fig5c_specialization.py",
    "regen_legible_fig5.py": "plot_figEC4_heterogeneity.py",
    "regen_fig7.py": "plot_figEC5_correlation.py",
    "r2_raw_products.py": "table1_structural.py",
    "r2_y_sens_regress.py": "tableEC4_y_sensitivity.py",
}
DATA = {
    "msom-willems.xls": "msom-willems.xls",
    "r2_tightness_large_results.csv": "tightness_large_results.csv",
    "r2_y_calibration_results.csv": "y_calibration_results.csv",
    "r2_buffer_investment_results.csv": "buffer_investment_results.csv",
    "r2_pareto_suppliers_results.csv": "pareto_suppliers_results.csv",
    "r2_specialization_results.csv": "specialization_results.csv",
    "r2_heterogeneity_results.csv": "heterogeneity_results.csv",
    "results_correlation_msom_willems.csv": "results_correlation_msom_willems.csv",
    "effective_bounds_data.csv": "effective_bounds_data.csv",
    "r2_y_sensitivity_raw.csv": "y_sensitivity_raw.csv",
    "r2_raw_products_results.csv": "raw_products_results.csv",
}

# generic text substitutions applied to every code file
SUBS = [
    (r"\bmain as M\b", "resilience as M"),
    (r"\bmain\.estimate\b", "resilience.estimate"),
    (r"\br2_y_sensitivity_raw\.csv", "y_sensitivity_raw.csv"),
    (r"\bimport r2_y_sensitivity as Y\b", "import y_sensitivity as Y"),
    (r"\br2_y_sensitivity\.Rbar_y", "y_sensitivity.Rbar_y"),
    (r"\bfrom r2_yaware import\b", "from yaware import"),
    (r"\br2_raw_products_results\.csv", "raw_products_results.csv"),
    (r"\br2_([a-z_]+)_results\.csv", r"\1_results.csv"),
    (r"\br2_buffer_investment\.py", "buffer_investment.py"),
    (r"\bcompute_eff_bounds\.py", "effective_bounds.py"),
    (r"\bmake_eff_plot\.py", "effective_bounds.py"),
]

# file-specific substitutions: (old, new) exact strings, each must occur
SPECIFIC = {
    "r2_buffer_investment.py": [
        ("subcritical/resilient config from Fig 4c (pr=0.6)", "subcritical/resilient multi-tier configuration (pr=0.6)"),
        ("supercritical/fragile config from Fig 4c (pr=2.4)", "supercritical/fragile multi-tier configuration (pr=2.4)"),
    ],
    "regen_fig5d_boundcmp.py": [("(Fig 4d)", "(Figure 4(d))")],
    "regen_fig6c_buffer.py": [("(Fig 6c)", "(Figure 5(a))")],
    "regen_fig6d_pareto.py": [("(Fig 6d)", "(Figure 5(b))")],
    "regen_fig6e_specialization.py": [("(Fig 6e)", "(Figure 5(c))")],
    "regen_fig7.py": [('print("saved 4-panel fig5")', 'print("saved results_correlation_msom_willems.pdf (Figure EC.5)")')],
    "compute_c.py": [("(data for Fig. EC.8 panels a-c)", "(data for Figure EC.5, panels a-c)"),
                     ("if __name__=='__main__':\n", "if __name__=='__main__':\n    np.random.seed(0)  # bindata.rmvbin uses the global NumPy RNG\n")],
    "r2_tightness_large.py": [("if __name__ == '__main__':\n", "if __name__ == '__main__':\n    np.random.seed(0)  # resilience.estimate_resilience uses the global NumPy RNG\n")],
    "r2_y_sens_regress.py": [
        ("=== TABLE 2 sensitivity: log-Rbar ~ log-K + log-r ===", "=== Table EC.4 (left): log-Rbar ~ log-K + log-r ==="),
        ("=== TABLE 3 sensitivity: log-REI ~ log-m + log-K + log-Rbar ===", "=== Table EC.4 (right): log-REI ~ log-m + log-K + log-Rbar ==="),
    ],
    "r2_raw_products.py": [
        ("Table 1 (r2_y_sensitivity.Rbar_y:", "Table EC.4 (y_sensitivity.Rbar_y:"),
        ("# REI column: Table 1 data", "# REI column (column (3) of Table 1): Table EC.4 data"),
    ],
}

MAIN_BLOCK_NEW = '''if __name__ == '__main__':
    print("resilience.py is the shared library imported by the scripts in this package "
          "(see README.md); it is not meant to be run directly.")
'''


def heterogeneity_plot(src):
    """Keep only the heterogeneity panels (Figure EC.4) of regen_legible_fig5.py."""
    head, _, rest = src.partition("# heterogeneity a/b")
    body = rest.split("# correlation sensitivity")[0]
    return head + "# Figure EC.4 (a)/(b): heterogeneity panels, re-plotted from heterogeneity_results.csv\n" + body.rstrip() + "\nprint('saved resilience_heterogeneity_a.pdf and resilience_heterogeneity_b.pdf (Figure EC.4)')\n"


STATS_TABLE = '''
# ---- Table EC.3: network statistics (paper orientation: edge i -> j iff j requires i) ----
print("\\nTable EC.3: K, avg. degree |E|/K, density |E|/(K^2-K), mu (max #customers), m (max #inputs), Rbar (AUC), 1-1/K")
for i in ids:
    Ap = A[i].T; K = Ap.shape[0]; E = int(Ap.sum())
    print(f"#{i}: K={K}  avg.deg={E/K:.2f}  density={E/(K*K-K):.3f}  mu={int(Ap.sum(1).max())}  "
          f"m={int(Ap.sum(0).max())}  Rbar={auc[i]:.3f}  conf={100*(1-1/K):.2f}%")
'''


def build():
    if os.path.exists(DST):
        shutil.rmtree(DST)
    os.makedirs(DST)
    for s, d in CODE.items():
        txt = open(os.path.join(SRC, s)).read()
        for old, new in SPECIFIC.get(s, []):
            assert old in txt, (s, old)
            txt = txt.replace(old, new)
        for pat, rep in SUBS:
            txt = re.sub(pat, rep, txt)
        if s == "main.py":
            i = txt.index("if __name__ == '__main__':")
            txt = txt[:i] + MAIN_BLOCK_NEW
        if s == "regen_legible_fig5.py":
            txt = heterogeneity_plot(txt)
            txt = txt.replace("from yaware import mc_resilience_y\n", "")
        if s == "regen_fig8.py":
            txt = txt.rstrip() + "\n" + STATS_TABLE
        assert "r2_" not in txt, (s, [l for l in txt.splitlines() if "r2_" in l])
        assert not re.search(r"\bmain as M\b|import main\b", txt), s
        open(os.path.join(DST, d), "w").write(txt)
    for s, d in DATA.items():
        shutil.copy2(os.path.join(SRC, s), os.path.join(DST, d))
    # Scrub the Excel last-user (WRITEACCESS) record, same length so the file layout is unchanged.
    xls = os.path.join(DST, "msom-willems.xls"); b = open(xls, "rb").read()
    name = b"Marios Papachristou"; assert b.count(name) == 1
    open(xls, "wb").write(b.replace(name, b"Anonymous".ljust(len(name))))
    EXTRA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "repro_package_files")
    for f in os.listdir(EXTRA):
        shutil.copy2(os.path.join(EXTRA, f), os.path.join(DST, f))
    os.chmod(os.path.join(DST, "run_all.sh"), 0o755)
    print("built", DST)


if __name__ == "__main__":
    build()
