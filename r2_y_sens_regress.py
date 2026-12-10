import numpy as np, pandas as pd, statsmodels.api as sm
raw=pd.read_csv('r2_y_sensitivity_raw.csv')
def stars(p): return '***' if p<0.01 else '**' if p<0.05 else '*' if p<0.1 else ''
def fit(df,endog,exog):
    d=df.replace([np.inf,-np.inf],np.nan).dropna(subset=[endog]+exog)
    return sm.OLS(d[endog],sm.add_constant(d[exog])).fit(), len(d)
print("=== TABLE 2 sensitivity: log-Rbar ~ log-K + log-r ===")
print(f"{'y/yfull':>8} {'N':>3} {'const':>13} {'log-K':>13} {'log-r':>13} {'R2':>6}")
for c in sorted(raw.c.unique()):
    df=raw[raw.c==c].copy()
    for col in ['K','r','m','Rbar','REI']: df['log-'+col]=np.log(df[col])
    m,N=fit(df,'log-Rbar',['log-K','log-r'])
    print(f"{c:>8} {N:>3} {m.params['const']:>8.3f}{stars(m.pvalues['const']):<5}"
          f"{m.params['log-K']:>8.3f}{stars(m.pvalues['log-K']):<5}"
          f"{m.params['log-r']:>8.3f}{stars(m.pvalues['log-r']):<5}{m.rsquared:>6.3f}")
print("\n=== TABLE 3 sensitivity: log-REI ~ log-m + log-K + log-Rbar ===")
print(f"{'y/yfull':>8} {'N':>3} {'log-m':>13} {'log-K':>13} {'log-Rbar':>13} {'R2':>6}")
for c in sorted(raw.c.unique()):
    df=raw[raw.c==c].copy()
    for col in ['K','r','m','Rbar','REI']: df['log-'+col]=np.log(df[col])
    m,N=fit(df,'log-REI',['log-m','log-K','log-Rbar'])
    print(f"{c:>8} {N:>3} {m.params['log-m']:>8.3f}{stars(m.pvalues['log-m']):<5}"
          f"{m.params['log-K']:>8.3f}{stars(m.pvalues['log-K']):<5}"
          f"{m.params['log-Rbar']:>8.3f}{stars(m.pvalues['log-Rbar']):<5}{m.rsquared:>6.3f}")
