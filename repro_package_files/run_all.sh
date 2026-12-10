#!/usr/bin/env bash
# Reproduce the figures and tables of "Structural Measures of Resilience for Supply Chains".
#
#   ./run_all.sh          re-plot every figure and recompute every table from the cached
#                         simulation results (*_results.csv etc.); takes a few minutes.
#   ./run_all.sh full     first rerun all Monte Carlo simulations (overwrites the caches),
#                         then re-plot; takes substantially longer.
#
# Run from this directory. Outputs (PDFs) are written here; tables are printed to stdout
# and also saved to tables_output.txt.
set -euo pipefail
cd "$(dirname "$0")"
export MPLBACKEND=Agg

run() { echo; echo ">>> python $*"; python "$@"; }

if [[ "${1:-}" == "full" ]]; then
    # Figure 4(d): bound comparison (the MT-sup row uses the exact-reach, binary-search estimator)
    run tightness_large.py
    run tightness_large.py --add-mt-sup
    # Figure 4(c), Figure 5(a)-(c), Figure EC.4
    run y_calibration.py
    run buffer_investment.py
    run pareto_suppliers.py
    run specialization.py
    run heterogeneity.py
    # Figure EC.5: panels (a)-(c) recompute at the rho grid stored in
    # results_correlation_msom_willems.csv; panel (d) from effective_bounds.py
    run correlation.py
    run effective_bounds.py
    # Table EC.4 (and column (3) of Table 1)
    run y_sensitivity.py
    # Table 1, columns (1)-(2): remove the cache so the y = 1 simulations are rerun
    rm -f raw_products_results.csv
fi

# ---------------- figures ----------------
run fig4ab_tiers_and_tolerance.py | tee tables_output.txt   # Figure 4(a),(b) and Table EC.3
run plot_fig4c_y_calibration.py
run plot_fig4d_bound_comparison.py
run plot_fig5a_buffer_investment.py
run plot_fig5b_pareto_suppliers.py
run plot_fig5c_specialization.py
run plot_figEC4_heterogeneity.py
run plot_figEC5_correlation.py

# ---------------- tables ----------------
run table1_structural.py   | tee -a tables_output.txt
run tableEC4_y_sensitivity.py | tee -a tables_output.txt

echo; echo "Done. Figures: *.pdf; tables: tables_output.txt"
