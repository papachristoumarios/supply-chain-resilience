import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, seaborn as sns
from math import comb
# Large two-tier network: R raws + C goods, each good needs 2 raws (reach Delta=2), resilient.
R=1000; C=1000; K=R+C; n=3; eps=0.2; Delta=2.0
def u_within(x,n,rho):                       # 2nd-order Bahadur within-product marginal
    z=x**n
    for j in range(2,n+1): z+=comb(n,j)*rho*(1-x)**(j/2)*x**(n-j/2)
    return float(np.clip(z,0,1))
def RG(rho,T=6000,seed=0):
    rng=np.random.default_rng(seed); conf=1-1.0/K; best=0.0
    for x in np.linspace(0.005,1.0,200):
        u=u_within(x,n,rho)
        B=rng.random((T,K))<u; raws=B[:,:R]; gs=B[:,R:]
        gf=gs|raws|np.roll(raws,-1,axis=1); F=raws.sum(1)+gf.sum(1)
        if np.mean(F<=eps*K)>=conf: best=x
        else: break
    return best
rhos=np.round(np.arange(-0.10,0.1001,0.02),3)
Rg=np.array([RG(r) for r in rhos])
lam=np.array([u_within(x,n,r)/x**n for x,r in zip(Rg,rhos)])          # lambda = u(x;rho)/x^n at operating point
sl_lo=np.sqrt(np.log(K)/(2*K)); sl_hi=np.sqrt(np.log(K)/(2*R))
rp=R*lam; Dp=Delta*lam                                                # r' = lambda r, Delta' = lambda Delta
upper=np.minimum((np.clip(eps*K/rp+sl_hi,0,None))**(1/n),1)
lower=(np.clip(eps/Dp-sl_lo,0,None))**(1/n)

sns.set_theme(); plt.rc('font',size=18); plt.rc('axes',titlesize=19); plt.rc('axes',labelsize=22)
plt.rc('xtick',labelsize=16); plt.rc('ytick',labelsize=16); plt.rc('legend',fontsize=14)
c=sns.color_palette()
fig,ax=plt.subplots(figsize=(5.6,5.6))
ax.axvspan(rhos.min()-0.008,0,color=c[2],alpha=0.08)
ax.axvline(0,ls=':',color='gray',lw=1.3)
ax.fill_between(rhos,lower,upper,color=c[0],alpha=0.12,zorder=1)
ax.plot(rhos,upper,'-',color=c[3],lw=2.4,label='Upper bound')
ax.plot(rhos,lower,'-',color=c[0],lw=2.4,label='Lower bound')
ax.plot(rhos,Rg,'o',color='black',ms=8,zorder=5,label=r'Monte Carlo $\hat R_G(\varepsilon)$')
ax.set_xlabel(r'Correlation $\rho$'); ax.set_ylabel(r'$R_G(\varepsilon)$')
ax.set_title(r'Effective parameter bounds')
ax.set_ylim(0,1); ax.legend(loc='lower left',framealpha=0.92)
plt.tight_layout(); plt.savefig('effective_bounds_correlation.pdf',bbox_inches='tight')
for a,b,l,u_,L in zip(rhos,Rg,lower,upper,lam): print(f'rho={a:+.2f} R={b:.3f} [{l:.3f},{u_:.3f}] lam={L:.2f}')
print('saved')
