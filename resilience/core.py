import argparse

import bindata
import cvxpy as cp
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

FONTSIZE = 20
FIGSIZE = 5

MEDIUM_SIZE = FONTSIZE
SMALL_SIZE = 0.75 * MEDIUM_SIZE
BIGGER_SIZE = 1.5 * MEDIUM_SIZE

plt.rc("font", size=SMALL_SIZE)  # controls default text sizes
plt.rc("axes", titlesize=SMALL_SIZE)  # fontsize of the axes title
plt.rc("axes", labelsize=MEDIUM_SIZE)  # fontsize of the x and y labels
plt.rc("xtick", labelsize=SMALL_SIZE)  # fontsize of the tick labels
plt.rc("ytick", labelsize=SMALL_SIZE)  # fontsize of the tick labels
plt.rc("legend", fontsize=SMALL_SIZE)  # legend fontsize
plt.rc("figure", titlesize=BIGGER_SIZE)  # fontsize of the figure title


def get_argparser():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--name",
        type=str,
        default="us_econ",
        choices=["us_econ", "er", "ba", "msom_willems", "wiot"],
    )
    parser.add_argument(
        "--num_suppliers",
        type=str,
        choices=["constant", "power_law", "exponential"],
        default="constant",
    )
    parser.add_argument("--n", type=str, default="1")
    parser.add_argument("--eps", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("-y", type=float, default=1.0)

    parser.add_argument("--us_econ_year", type=int, default=2020)
    parser.add_argument("--us_econ_year_min", type=int, default=2000)
    parser.add_argument("--us_econ_year_max", type=int, default=2020)
    parser.add_argument("--us_econ_year_step", type=int, default=5)

    parser.add_argument("--msom_idx", type=int, default=10)
    parser.add_argument("--msom_idx_min", type=int, default=10)
    parser.add_argument("--msom_idx_max", type=int, default=38)
    parser.add_argument("--msom_idx_step", type=int, default=10)

    parser.add_argument("--er_p", type=float, default=0.5)
    parser.add_argument("--er_K", type=int, default=100)
    parser.add_argument("--er_p_min", type=float, default=0.1)
    parser.add_argument("--er_p_max", type=float, default=1)
    parser.add_argument("--er_p_linspace", type=int, default=10)

    parser.add_argument("--ba_K", type=int, default=100)
    parser.add_argument("--ba_m", type=int, default=1)
    parser.add_argument("--ba_m_min", type=int, default=1)
    parser.add_argument("--ba_m_max", type=int, default=5)
    parser.add_argument("--ba_m_step", type=int, default=1)

    parser.add_argument(
        "--wiot_countries", default="USA,JPN,GBR,CHN,IDN,IND", type=str
    )
    parser.add_argument("--wiot_country", default="CHN", type=str)

    parser.add_argument("--sf_K", type=int, default=100)

    return parser.parse_args()


def get_n(arg, A):

    if arg.isnumeric():
        result = int(arg) * np.ones(A.shape[0])
    elif arg == "deg":
        result = A.sum(1) + 1
    elif arg.startswith("PL"):
        alpha = float(arg.split(":")[-1])
        result = np.random.zipf(alpha, A.shape[0])
    elif arg.startswith("U"):
        a, b = map(int, arg.split(":")[1:])
        result = np.random.randint(a, b + 1, A.shape[0])
    else:
        raise ValueError(f"Unknown n: {arg}")
    return result.astype(int)


def calculate_binomial_coefficients(n):
    coefficients = np.zeros((n + 1, n + 1))
    for i in range(n + 1):
        for j in range(i + 1):
            if j == 0 or j == i:
                coefficients[i][j] = 1
            else:
                coefficients[i][j] = (
                    coefficients[i - 1][j - 1] + coefficients[i - 1][j]
                )
    return coefficients


def calculate_failure_probability_bahadur(
    x, n, K, rho, mode="correlated_suppliers"
):
    z = 0
    q = x**n
    if mode == "correlated_suppliers":
        C = calculate_binomial_coefficients(n)
        z = q
        for j in range(2, n + 1):
            z += C[n, j] * rho * (1 - x) ** (j / 2) * x ** (n - j / 2)
    elif mode == "correlated_products":
        C = calculate_binomial_coefficients(K)
        for b in range(0, K):
            temp = 1
            for j in range(2, K + 1):
                for r in range(0, min(j, b + 1) + 1):
                    temp += (
                        C[j, r]
                        * C[K - j, j - r]
                        * rho
                        * (1 - q) ** (j / 2)
                        * q ** (j / 2 - r)
                    )

            z += temp * C[K - 1, b] * q ** (b + 1) * (1 - q) ** (K - b - 1)

    elif mode == "correlated_all":
        N = n * K

        C = calculate_binomial_coefficients(N)

        for b in range(0, N - n + 1):
            temp = 1
            for j in range(2, N + 1):
                for r in range(0, min(j, b + n) + 1):
                    temp += (
                        C[j, r]
                        * C[N - j, j - r]
                        * rho
                        * (1 - x) ** (j / 2)
                        * x ** (j / 2 - r)
                    )

            z += temp * C[N - n, b] * x ** (b + n) * (1 - x) ** (N - n - b)

    return z


def get_label(args, key):
    if args.name == "us_econ":
        return f"Year: {key}"
    elif args.name in ["er", "rdag"]:
        return f"$p = {key:.2f}$"
    elif args.name == "ba":
        return f"$m = {key}$"
    elif args.name == "msom_willems":
        return f"Network #{key}"
    elif args.name == "wiot":
        return f"Country: {key}"
    else:
        return key


def estimate_resilience(
    A,
    n,
    eps,
    T,
    intervention_idx=[],
    y=1,
    x_lo=0,
    x_hi=1,
    rho=0,
    mode="correlated_suppliers",
):
    K = A.shape[0]

    lo = 0
    x = np.linspace(x_lo, 1, 100)
    hi = min(np.searchsorted(x, x_hi), len(x) - 1)

    lb = 1 - 1 / K

    best = 0  # x[0] = x_lo; returned if no grid point passes
    while lo <= hi:
        mid = (lo + hi) // 2
        p_est, _ = estimate(
            A,
            n,
            eps,
            T,
            x[mid],
            intervention_idx,
            mode="survival_probability",
            y=y,
            rho=rho,
            correlation_mode=mode,
        )
        p_std = np.sqrt(p_est * (1 - p_est) / T)
        print(
            f"x = {x[mid]:.3f}, Pr[S ≥ {1 - eps:.3f} * K] = {p_est:.3f} ± "
            f"{p_std:.3f}"
        )
        if p_est < lb:
            hi = mid - 1
        else:
            best = mid  # largest grid point found safe so far
            lo = mid + 1

    return x[best]


def estimate_resilience_auc(
    A,
    n,
    T,
    intervention_idx=[],
    y=1,
    num_linspace=10,
    rho=0,
    eps_min=0,
    eps_max=1,
    x_lo=0,
    x_hi=1,
):

    eps_range = np.linspace(eps_min, eps_max, num_linspace)[::-1]

    auc = 0

    for i in range(1, len(eps_range)):
        R_mc = estimate_resilience(
            A,
            n,
            eps_range[i],
            T,
            intervention_idx,
            y=y,
            x_lo=x_lo,
            x_hi=x_hi,
            rho=rho,
        )
        auc += R_mc * (eps_range[i - 1] - eps_range[i])
        x_hi = R_mc

        if R_mc == 0:
            break

    return auc / (eps_max - eps_min)


def sample_survivals(x, K, n_arr, rho, mode="correlated_all"):

    if rho == 0:
        U = np.random.uniform(size=(K))
        W = (U <= 1 - x**n_arr).astype(np.int64)
    elif mode == "correlated_suppliers":
        W = np.zeros(K)
        for i, n in enumerate(n_arr):
            eye = np.eye(n)
            margprob = x * np.ones(n)
            bincorr = rho * (1 - eye) + eye
            commonprob = bindata.bincorr2commonprob(
                bincorr=bincorr, margprob=margprob
            )
            W[i] = (
                1
                - bindata.rmvbin(
                    N=1, commonprob=commonprob, margprob=margprob
                ).prod()
            )
    elif mode == "correlated_products":
        eye = np.eye(K)
        margprob = x**n_arr * np.ones(K)
        bincorr = rho * (1 - eye) + eye
        commonprob = bindata.bincorr2commonprob(
            bincorr=bincorr, margprob=margprob
        )
        W = (
            1 - bindata.rmvbin(N=1, commonprob=commonprob).ravel()
        )  # rmvbin draws failures; W = survivals
    elif mode == "correlated_all":
        N = np.sum(n_arr)
        eye = np.eye(N)
        margprob = x * np.ones(N)
        bincorr = rho * (1 - eye) + eye
        commonprob = bindata.bincorr2commonprob(
            bincorr=bincorr, margprob=margprob
        )
        U = bindata.rmvbin(N=1, commonprob=commonprob)
        W = np.zeros(K)
        j = 0

        for i in range(K):
            W[i] = (
                1 - U.ravel()[j : j + n_arr[i]].prod()
            )  # product survives unless all its suppliers fail
            j += n_arr[i]

    return W


def estimate(
    A,
    n,
    eps,
    T,
    x,
    intervention_idx,
    mode="survival_probability",
    y=1,
    rho=0,
    correlation_mode="correlated_suppliers",
):

    n_arr = get_n(n, A)

    correct = np.zeros(T)
    K = A.shape[0]

    for t in range(T):
        Y = (np.random.uniform(size=(K, K)) <= y).astype(np.float64)
        AY = A * Y

        W = sample_survivals(x, K, n_arr, rho, mode=correlation_mode).astype(
            np.int64
        )

        if len(intervention_idx) > 0:
            W[intervention_idx] = 1

        Z = W.copy()
        for _ in range(K + 1):  # fixed point reached within depth+1 sweeps
            Z_old = Z.copy()
            for i in range(K):
                Z[i] = np.prod(Z[AY[i, :].nonzero()[0]]) * W[i]

            if np.all(np.isclose(Z, Z_old)):
                break

        S = Z.sum()

        if S >= (1 - eps) * K and mode == "survival_probability":
            correct[t] = 1
        elif mode == "survivals":
            correct[t] = S
        elif mode == "failures":
            correct[t] = K - S

    return correct.mean(), correct.std()


def number_of_failures_lp(A, n, x, y, intervention_idx, intervention_value=0):
    K = A.shape[0]
    n_arr = get_n(n, A)
    ones = np.ones((K, 1))
    u = np.power(x, n_arr)

    u[intervention_idx] = np.power(intervention_value, n_arr[intervention_idx])
    u = u.astype(float).reshape(
        K, 1
    )  # column vector: avoids (K,1)+(K,) broadcasting to a KxK constraint

    beta = cp.Variable((K, 1))
    objective = cp.Maximize(cp.sum(beta))

    # Code convention A[i,j]=1 iff i requires j, so (A @ beta)_i sums over the
    # inputs of i.
    # (Paper's eq. (lp) is written with the supplier->customer matrix A_paper =
    # A.T.)
    constraints = [beta >= 0, beta <= ones, beta <= y * (A @ beta) + u]

    prob = cp.Problem(objective, constraints)
    result = prob.solve()

    return result


def resilience_lb_lp(A, eps, y, n):

    if not n.isnumeric():
        raise ValueError(f"Only numeric values of n are supported, got {n}")

    K = A.shape[0]

    gamma = cp.Variable((K, 1))

    objective = cp.Minimize(cp.sum(gamma))

    constraints = [
        gamma >= 0,
        (np.eye(K) - y * A.T) @ gamma >= 1,
    ]  # dual of number_of_failures_lp (code convention)

    prob = cp.Problem(objective, constraints)
    result = (eps / prob.solve()) ** (1 / int(n))

    gamma_dict = {i: gamma.value[i] for i in range(K)}

    return result, gamma_dict


def resilience_ub(A, eps, y, n):
    if isinstance(n, str):
        if not n.isnumeric():
            raise ValueError(
                f"Only numeric values of n are supported, got {n}"
            )
        n = int(n)

    K = A.shape[0]
    r = int(
        np.sum(np.sum(A, 1) == 0)
    )  # raw products: no inputs (zero row-sum)

    print(f"K = {K}, r = {r}")

    # Corrected raw-count ceiling: F >= F_R ~ Bin(r, x^n); a lower-tail
    # Hoeffding
    # certifies infeasibility at r x^n = eps K + sqrt(r log K / 2), giving
    #   R_G(eps) <= (eps K / r + sqrt(log K / 2r))^(1/n).
    val = eps * K / r + np.sqrt(np.log(K) / (2 * r))
    return val ** (1.0 / n), r


def resilience_lb_theorem1(A, eps, n):
    """Corrected Theorem 1 (parameter-form) lower bound, for DAGs.

    Uses the downstream-flow graph F = A.T (edge i -> j iff i is an input
    to j).
      mu      = max out-degree in flow (= max #products depending on one)
      D       = depth (longest directed path)
      c       = #final goods (sinks, zero out-degree in flow)
      Delta   = max{mu^D, D} + c  (parameter cap on the max downstream reach)
      Delta_a = max_i |descendants(i)| (the *actual* max reach; tighter)
    Returns (lb_param, lb_reach, info), the parameter-cap and actual-reach LBs:
      lb = (eps / Delta - sqrt(log K / 2K))^(1/n), clipped at 0.
    """
    if isinstance(n, str):
        n = int(n)
    K = A.shape[0]
    F = (np.asarray(A).T > 0).astype(int)  # downstream-flow adjacency
    G = nx.from_numpy_array(F, create_using=nx.DiGraph)
    mu = int(F.sum(1).max()) if F.sum() > 0 else 0  # max out-degree (flow)
    c = int(np.sum(F.sum(1) == 0))  # finals (sinks)
    if not nx.is_directed_acyclic_graph(G):
        return (
            None,
            None,
            dict(
                mu=mu, c=c, D=None, Delta=None, Delta_actual=None, is_dag=False
            ),
        )
    D = nx.dag_longest_path_length(G)
    Delta = (max(mu**D, D) if D >= 1 else 1) + c  # parameter cap
    Delta_actual = max(
        (1 + len(nx.descendants(G, i)) for i in G.nodes()), default=1
    )
    corr = np.sqrt(np.log(K) / (2 * K))
    lb_param = max(eps / Delta - corr, 0.0) ** (1.0 / n)
    lb_reach = max(eps / Delta_actual - corr, 0.0) ** (1.0 / n)
    return (
        lb_param,
        lb_reach,
        dict(
            mu=mu,
            c=c,
            D=D,
            Delta=Delta,
            Delta_actual=Delta_actual,
            is_dag=True,
        ),
    )


def rei(A, eps, y, n, x, x_new):

    K = A.shape[0]
    PI = np.zeros(K)

    p_start = number_of_failures_lp(A, n, x, y, [], intervention_value=0)

    for i in range(K):
        p_end = number_of_failures_lp(
            A, n, x, y, [i], intervention_value=x_new
        )

        PI[i] = (p_start - p_end) / (x_new - x)

    REI = np.max(np.abs(PI))

    return REI


def rei_ttr_katz(A, eps, y, n, x):
    n_arr = get_n(n, A)

    # Katz centrality on G^R (paper: (I - y A_paper)^{-1} 1 with A_paper =
    # A.T): downstream reach.
    katz_reverse = np.linalg.inv(np.eye(A.shape[0]) - y * A.T) @ np.ones(
        (A.shape[0], 1)
    )

    max_katz = np.max(katz_reverse)

    rei_ttr = n_arr * x ** (n_arr - 1) * max_katz

    return rei_ttr


def rei_ttr_katz_auc(A, eps, y):

    # Katz centrality on G^R (paper: (I - y A_paper)^{-1} 1 with A_paper =
    # A.T): downstream reach.
    katz_reverse = np.linalg.inv(np.eye(A.shape[0]) - y * A.T) @ np.ones(
        (A.shape[0], 1)
    )

    max_katz = np.max(katz_reverse)

    return max_katz


def load_us_economy(args):
    A = {}
    y = {}
    labels = {}
    year_range = np.arange(
        args.us_econ_year_min,
        args.us_econ_year_max + 1,
        args.us_econ_year_step,
    )

    for year in year_range:
        df = pd.read_excel(
            "data/import_matrices.xlsx", sheet_name=str(year), skiprows=5
        )
        values = df.values[2:67, 2:67]
        values[np.where(values == "...")] = 0
        values = values.astype(np.int64)
        labels[year] = df.values[0, 2:67]
        # BEA rows = commodities (inputs), columns = using industries;
        # transpose to the code
        # convention A[i,j]=1 iff product i requires product j (row i = inputs
        # of i).
        A[year] = (values > 0).astype(np.float64).T
        y[year] = 1 / (
            1e-5 + max(A[year].sum(0).max(), A[year].sum(1).max())
        )  # y_max = 1/(max{m,mu}+1e-5)

    return A, y, labels


def load_msom_willems(args):
    A = {}
    y = {}
    labels = {}
    depths = {}

    id_range = np.arange(
        args.msom_idx_min, args.msom_idx_max + 1, args.msom_idx_step
    )

    plt.figure(figsize=(FIGSIZE, FIGSIZE))
    plt.title("Tier Distribution for Supply-networks from Willems (2008)")
    plt.ylabel("Number of Nodes")
    plt.xlabel("Tier")

    max_val = -1
    for i, idx in enumerate(id_range):
        df = pd.read_excel(
            "data/msom-willems.xls",
            sheet_name=f"{'0' if idx < 10 else ''}{idx}_LL",
        )
        G = nx.from_pandas_edgelist(
            df, "sourceStage", "destinationStage", create_using=nx.DiGraph
        )
        # sheet edges: sourceStage -> destinationStage (supplier -> customer).
        # Transpose to the code
        # convention A[i,j]=1 iff product i requires product j (row i = inputs
        # of i).
        A[idx] = nx.to_numpy_array(G).astype(np.float64).T
        y[idx] = 1 / (
            1e-5 + max(A[idx].sum(0).max(), A[idx].sum(1).max())
        )  # y_max = 1/(max{m,mu}+1e-5)

        df_stat = pd.read_excel(
            "data/msom-willems.xls",
            sheet_name=f"{'0' if idx < 10 else ''}{idx}_SD",
        )

        values, counts = np.unique(df_stat["relDepth"], return_counts=True)
        values = 1 + values.astype(np.int64)
        max_val = max(max_val, values.max())

        labels[idx] = f"{idx}/{values.max() + 1}"

        plt.bar(
            values + 0.2 * i,
            counts,
            0.2,
            label=f"{get_label(args, idx)}, Num Tiers: {values.max() + 1}, "
            f"Num Edges: {int(A[idx].sum())}",
        )

    plt.xticks(np.arange(1, 1 + max_val), np.arange(1, 1 + max_val))

    plt.xlim(1, max_val)
    plt.legend()
    plt.tight_layout()
    plt.savefig("output/statistics.pdf", bbox_inches="tight")

    return A, y, labels, depths


def load_random(args):

    A = {}
    y = {}
    labels = {}

    if args.name in ["er", "rdag"]:
        rng = np.linspace(args.er_p_min, args.er_p_max, args.er_p_linspace)
    elif args.name == "ba":
        rng = np.arange(args.ba_m_min, args.ba_m_max + 1, args.ba_m_step)
    elif args.name == "sf":
        rng = [(0.41, 0.54, 0.05, 0.2, 0)]

    for r in rng:
        if args.name in ["er", "rdag"]:
            G = nx.erdos_renyi_graph(
                args.er_K, r, seed=args.seed, directed=True
            )
        elif args.name == "ba":
            G = nx.barabasi_albert_graph(args.ba_K, r, seed=args.seed)
        elif args.name == "sf":
            alpha, beta, gamma, delta_in, delta_out = r
            G = nx.scale_free_graph(
                args.sf_K,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                delta_in=delta_in,
                delta_out=delta_out,
            )

        A[r] = nx.to_numpy_array(G)

        if args.name == "rdag":
            A[r] = np.triu(A[r])

        y[r] = 1 / (
            1e-5 + max(A[r].sum(0).max(), A[r].sum(1).max())
        )  # y_max = 1/(max{m,mu}+1e-5)
        labels[r] = []

    return A, y, labels


def load_wiot(args):

    df = pd.read_excel(
        "data/wiot.xlsb", sheet_name="2014", skiprows=2, nrows=2410
    )

    countries = args.wiot_countries.split(",")

    indices = {}

    for country in countries:
        indices[country] = (+float("inf"), -float("inf"))

    for i in range(df.values[:, 2].shape[0]):
        if df.values[i, 2] in countries:
            start, end = indices[df.values[i, 2]]
            start = min(start, i)
            end = max(end, i)
            indices[df.values[i, 2]] = (start, end)

    A = {}
    y = {}
    labels = {}

    for country in countries:
        start, end = indices[country]
        values = df.values[start : end + 1, start + 1 : end + 2].astype(
            np.float64
        )
        # WIOT rows = supplying sectors, columns = using sectors; transpose to
        # the code convention.
        A[country] = (values > 0).astype(np.float64).T
        idx = np.arange(A[country].shape[0])
        A[country][idx, idx] = 0
        y[country] = 1 / (
            1e-5 + max(A[country].sum(0).max(), A[country].sum(1).max())
        )  # y_max = 1/(max{m,mu}+1e-5)
        labels[country] = df.values[start : end + 1, 1]
    # import pdb; pdb.set_trace()

    return A, y, labels
