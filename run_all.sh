#!/usr/bin/env bash
# Reproduce the figures and tables of "Structural Measures of Resilience for Supply Chains".
#
#   ./run_all.sh          re-plot every figure and recompute every table from the cached
#                         simulation results in results/; takes about a minute.
#   ./run_all.sh full     first rerun all Monte Carlo simulations (overwrites results/),
#                         then re-plot; takes substantially longer.
#
# Figures are written to output/; tables are printed and saved to output/tables.txt.
set -euo pipefail
cd "$(dirname "$0")"
export MPLBACKEND=Agg
mkdir -p output

run() { echo; echo ">>> python $*"; python "$@"; }

if [[ "${1:-}" == "full" ]]; then
    # Figure 4(d): bound comparison (the MT-sup row uses the exact-reach, binary-search estimator)
    run experiments/tightness_large.py
    run experiments/tightness_large.py --add-mt-sup
    # Figure 4(c), Figure 5(a)-(c), Figure EC.4
    run experiments/y_calibration.py
    run experiments/buffer_investment.py
    run experiments/pareto_suppliers.py
    run experiments/specialization.py
    run experiments/heterogeneity.py
    # Figure EC.5: panels (a)-(c) recompute at the rho grid stored in
    # results/results_correlation_msom_willems.csv; panel (d) from effective_bounds.py
    run experiments/correlation.py
    run experiments/effective_bounds.py
    # Table EC.4 (and column (3) of Table 1)
    run experiments/y_sensitivity.py
    # Table 1, columns (1)-(2): remove the cache so the y = 1 simulations are rerun
    rm -f results/raw_products_results.csv
fi

# ---------------- figures ----------------
run plots/fig4ab_tiers_and_tolerance.py | tee output/tables.txt   # Figure 4(a),(b) and Table EC.3
run plots/plot_fig4c_y_calibration.py
run plots/plot_fig4d_bound_comparison.py
run plots/plot_fig5a_buffer_investment.py
run plots/plot_fig5b_pareto_suppliers.py
run plots/plot_fig5c_specialization.py
run plots/plot_figEC4_heterogeneity.py
run plots/plot_figEC5_correlation.py

# ---------------- tables ----------------
run tables/table1_structural.py       | tee -a output/tables.txt
run tables/tableEC4_y_sensitivity.py  | tee -a output/tables.txt

echo; echo "Done. Figures: output/*.pdf; tables: output/tables.txt"
