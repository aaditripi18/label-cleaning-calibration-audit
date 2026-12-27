"""Numerical check of every new theory statement on synthetic populations."""
import numpy as np
r=np.random.RandomState(0);n=4_000_000
eta=r.beta(1,1.5,n);m=np.minimum(eta,1-eta);h=(eta>.5)*1.
y=r.rand(n)<eta
def cal(q,y,B=400): 
    o=np.argsort(q,kind='stable');return sum(abs(q[i].mean()-y[i].mean())*len(i) for i in np.array_split(o,B))/len(q)
def cal01(q,y): return sum(abs(q[q==v].mean()-y[q==v].mean())*(q==v).mean() for v in(0,1))
for f in(.1,.2,.4):
    q=eta+f*(1-2*eta);print('Cor1 r',f,'untouched: calibration error',cal(q,y).round(4),'mean prob error',abs(q-eta).mean().round(4),'r(1-2E m)',round(f*(1-2*m.mean()),4),'| deleted',cal01(h,y).round(4),m.mean().round(4))
e=np.linspace(1e-6,1-1e-6,400001);bad=0
for a in np.arange(0,1,.07):
    for b in np.arange(0,1,.07):
        if a+b>=1:continue
        w=np.minimum(e,1-e)>abs(b*(1-e)-a*e);v=(e>b/(1+a+b))&(e<(1+b)/(1+a+b));bad+=(w!=v).mean()>1e-4
print('Cor2 mismatching rate pairs',bad)
# Prop 5: variance, bound, Hoeffding, audit mistakes
N=[1200,4800];E=[np.arange(k)<k*s for k,s in zip(N,(.6,.05))];R=[];Rw=[];w=.1;T=20000;M=100;pi=np.array(N)/6000
for _ in range(T):
    x=xw=0
    for g in(0,1):
        s=E[g][r.randint(0,N[g],M)] if 0 else E[g][r.permutation(N[g])[:M]] if _<4000 else None
        if s is None:break
        x+=pi[g]*s.mean();xw+=pi[g]*(s^(r.rand(M)<w)).mean()
    if s is None:break
    R.append(x);Rw.append(xw)
R=np.array(R);tr=sum(p*q.mean() for p,q in zip(pi,E));S=(pi**2/M).sum();v=sum(p*p*(1-M/k)*q.var(ddof=1)/M for p,k,q in zip(pi,N,E))
print('Prop5 true',tr,'mean',R.mean().round(4),'sd',R.std().round(4),'formula',round(v**.5,4),'bound',round((S/4)**.5,4),'Hoeffding 95%',round((np.log(40)*S/2)**.5,4),'| wrong answers mean',np.mean(Rw).round(4),'formula',round(tr+w*(1-2*tr),4))
