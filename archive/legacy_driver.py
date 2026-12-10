"""Former interactive driver of main.py (now resilience/core.py): uncomment the call you need."""
import os, sys
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT); os.chdir(_ROOT)  # paths below are relative to the repository root
os.makedirs('output', exist_ok=True)
from resilience.core import *

if __name__ == '__main__':
    sns.set_theme()
    args = get_argparser()

    # Load/generate data
    if args.name == 'us_econ':
        A, y, labels = load_us_economy(args)
        depths = None
    elif args.name in ['er', 'ba', 'sf', 'rdag']:
        A, y, labels = load_random(args)
        depths = None
    elif args.name == 'msom_willems':
        A, y, labels, depths = load_msom_willems(args)
    elif args.name == 'wiot':
        A, y, labels = load_wiot(args)

    import pdb; pdb.set_trace()

   
    # expected_number_of_failures_vs_lp(args, A, y)
    # resilience_lb_vs_key(args, A, y, labels)
    # resilience_lb_vs_y(args, A, y, labels)
    # resilience_monte_carlo_vs_eps(args, A)
    # resilience_monte_carlo_vs_intervention(args, A)
    resilience_correlation(args, A, y, labels)
    # resilience_scatter(args, A, y, labels)





