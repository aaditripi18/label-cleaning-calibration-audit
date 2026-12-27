"""Crossovers by measure and clipping level (Section 3.3, Appendix A.8). Excess log loss is KL(eta || prediction)."""
import json,numpy as np
kl=lambda p,q:p*np.log(p/q)+(1-p)*np.log((1-p)/(1-q));m=np.linspace(1e-5,.49999,1_000_000);o={}
for r in(.05,.1,.2,.3,.4):
    et=m+r*(1-2*m);o[r]=dict(abs=r/(1+2*r))
    for c in(1e-2,1e-3,1e-4):w=kl(m,np.maximum(et,c))<kl(m,c);assert np.diff(w.astype(int)).sum()==1 and w[-1];o[r][str(c)]=float(m[np.argmax(w)])
    print(r,{k:round(100*v,1) for k,v in o[r].items()})
# signed calibration gap in one bin: predictions of a one-sided group of points (h=1): observed 1-m, predicted 1 after deletion, 1-m-r(1-2m) before
# asymmetric flips: eta where deletion is worse, for r1=.3 (class 1), r0=.05
e=np.linspace(1e-5,1-1e-5,1_000_000);r1,r0=.3,.05;w=np.minimum(e,1-e)>abs(r0*(1-e)-r1*e);c=e[1:][np.diff(w.astype(int))!=0];print('asym worse region edges',c.round(4),'formula low',r0/(1+r0+r1),'high',(1+0)/(1+r1+r0)*(1-0) if 0 else (1+(-r0)*-1-0)/(1+r0+r1))
print('zero-noise point',r0/(r0+r1));json.dump({str(k):v for k,v in o.items()},open('analysis/clip.json','w'))
