import sys; sys.path.insert(0,"."); import numpy as np, pandas as pd, main as M
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, seaborn as sns
def big():
    sns.set_theme()
    plt.rc('font', size=19); plt.rc('axes', titlesize=21)
    plt.rc('axes', labelsize=25); plt.rc('xtick', labelsize=19)
    plt.rc('ytick', labelsize=19); plt.rc('legend', fontsize=17)
    plt.rc('lines', markersize=8, linewidth=2.2)
FS=M.FIGSIZE; colors=sns.color_palette()

# heterogeneity a/b
dh=pd.read_csv('r2_heterogeneity_results.csv')
short={'Multi-tier (w=4,D=20,p=.15)':'Multi-tier','Willems \\#10':'Network #10'}; nets=list(short)
big(); plt.figure(figsize=(FS,FS))
for name in nets:
    d=dh[(dh.net==name)&(dh.kind=='homogeneous')]; plt.plot(d.nbar,d.R,'o-',label=short[name])
plt.xlabel('Suppliers/product $n$'); plt.ylabel(r'$\hat R_G(\varepsilon)$'); plt.title('Homogeneous multi-sourcing'); plt.legend()
plt.savefig('resilience_heterogeneity_a.pdf',bbox_inches='tight')
big(); plt.figure(figsize=(FS,FS))
for name in nets:
    h=dh[(dh.net==name)&(dh.kind=='hetero(mean=4)')]; plt.plot(h.q,h.R,'s-',label=short[name])
plt.xlabel('Frac. single-sourced'); plt.ylabel(r'$\hat R_G(\varepsilon)$'); plt.title(r'Bottlenecks ($n=4$)'); plt.legend()
plt.savefig('resilience_heterogeneity_b.pdf',bbox_inches='tight')

# correlation sensitivity (positive)
dc=pd.read_csv('r2_corr_sensitivity_results.csv')
big(); plt.figure(figsize=(FS,FS))
for k,idx in enumerate(sorted(dc.net.unique())):
    d=dc[dc.net==idx]; plt.plot(d.rho,d.R,'o-',color=colors[k],label=f'#{idx}')
plt.xlabel(r'Correlation $\rho$'); plt.ylabel(r'$\hat R_G(\varepsilon)$'); plt.title('Within-product corr.')
plt.ylim(bottom=0); plt.legend(title='Network'); plt.savefig('resilience_correlation_sensitivity.pdf',bbox_inches='tight')

# negative correlation
dn=pd.read_csv('r2_negative_corr_results.csv'); floor=-1.0/(10-1)
big(); plt.figure(figsize=(FS,FS))
for k,idx in enumerate(sorted(dn.net.unique())):
    d=dn[dn.net==idx]; plt.plot(d.rho,d.R,'o-',color=colors[k],label=f'#{idx}')
plt.axvline(0,ls=':',color='gray'); plt.axvspan(-0.16,0,alpha=0.10,color='green')
plt.xlabel(r'Correlation $\rho$'); plt.ylabel(r'$\hat R_G(\varepsilon)$'); plt.title(r'Negative vs. positive ($n=3$)')
plt.ylim(bottom=0); plt.legend(title='Network'); plt.savefig('resilience_negative_correlation.pdf',bbox_inches='tight')
print("FIG5 panels done")
