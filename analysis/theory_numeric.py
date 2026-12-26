"""Numerical check of the statements printed in the paper (synthetic populations only)."""
import numpy as np
r=np.random.RandomState(1); n=2_000_000
# Theorem 1: ideal filter, class-independent flips -> |q-eta| = m, population mean = share of correct labels deleted
print('T1  population | r | E[m] | mean |q-eta| | share of rows correct and deleted | among correct rows')
for nm,e in(('Beta(.5,.5)',r.beta(.5,.5,n)),('Beta(2,2)',r.beta(2,2,n)),('Beta(8,8)',r.beta(8,8,n))):
    m=np.minimum(e,1-e);h=e>.5
    for q in(0,.1,.3):
        y=r.rand(n)<e;f=r.rand(n)<q;o=y^f;k=o==h;b=np.minimum((e*200).astype(int),199);d=0
        c=np.bincount(b[k],minlength=200);s=np.bincount(b[k],o[k],200);E=np.bincount(b,e,200);N=np.bincount(b,minlength=200);ok=c>0
        d=abs(s[ok]/c[ok]-E[ok]/N[ok])@N[ok]/n; g=(~k&~f)
        print(f'  {nm} {q} {m.mean():.4f} {d:.4f} {g.mean():.4f} {g.sum()/(~f).sum():.4f}')
# general keep rule
e=.3;q=.2;et=e*(1-q)+(1-e)*q;k1,k0=.4,.9;N=5_000_000;y=r.rand(N)<e;o=y^(r.rand(N)<q);k=r.rand(N)<np.where(o,k1,k0);print('general rule: simulated %.4f formula %.4f'%(o[k].mean(),et*k1/(et*k1+(1-et)*k0)))
# Theorem 2 and log-loss version: excess log loss with clipping c. raw: KL(eta||etat); deletion: KL(eta||clip(h))
kl=lambda p,q:p*np.log(p/q)+(1-p)*np.log((1-p)/(1-q))
for c in(1e-2,1e-3):
    for q in(.1,.2,.4):
        m=np.linspace(1e-4,.4999,200000);raw=kl(m,m+q*(1-2*m));dl=kl(m,c);i=np.argmax(dl>raw);br=(m-c)**2>(q*(1-2*m))**2
        print(f'clip {c} r {q}: abs-error crossover {q/(1+2*q):.4f} | Brier crossover {m[np.argmax(br)]:.4f} | log-loss crossover {m[i]:.4f} | single crossing {np.diff((dl>raw).astype(int)).sum()==1 and (dl>raw)[-1]}')
