import sys; sys.path.insert(0,"."); import pandas as pd, main as M
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, seaborn as sns
df=pd.read_csv('r2_heterogeneity_results.csv')
short={'Multi-tier (w=4,D=20,p=.15)':'Multi-tier','Willems \\#10':'Network \\#10'}
nets=list(short.keys())
def style():
    sns.set_theme()
    plt.rc('font', size=M.SMALL_SIZE); plt.rc('axes', titlesize=M.SMALL_SIZE)
    plt.rc('axes', labelsize=M.MEDIUM_SIZE); plt.rc('xtick', labelsize=M.SMALL_SIZE)
    plt.rc('ytick', labelsize=M.SMALL_SIZE); plt.rc('legend', fontsize=0.8*M.SMALL_SIZE)
# panel (a): homogeneous multi-sourcing
style(); plt.figure(figsize=(M.FIGSIZE,M.FIGSIZE))
for name in nets:
    d=df[(df.net==name)&(df.kind=='homogeneous')]
    plt.plot(d.nbar, d.R, marker='o', label=short[name])
plt.xlabel('Suppliers per product $n$'); plt.ylabel(r'$\hat R_G(\varepsilon)$')
plt.title('Homogeneous multi-sourcing'); plt.legend()
plt.savefig('resilience_heterogeneity_a.pdf', bbox_inches='tight'); print("saved a")
# panel (b): bottlenecks
style(); plt.figure(figsize=(M.FIGSIZE,M.FIGSIZE))
for name in nets:
    h=df[(df.net==name)&(df.kind=='hetero(mean=4)')]
    plt.plot(h.q, h.R, marker='s', label=short[name])
plt.xlabel('Fraction single-sourced'); plt.ylabel(r'$\hat R_G(\varepsilon)$')
plt.title(r'Bottlenecks (mean $n=4$)'); plt.legend()
plt.savefig('resilience_heterogeneity_b.pdf', bbox_inches='tight'); print("saved b")
