"""Numerical check of the two planned theorems on a synthetic population (no data set used)."""
import numpy as np, pandas as pd
r=np.random.RandomState(0); n=2_000_000; x=r.rand(n)
def L1(q,t,b=400):                       # calibration error of score q against true probability t
    k=np.minimum((q*b).astype(int),b-1); d=np.bincount(k,q-t,b); return abs(d).sum()/len(q)
print('Theorem 1: deleted share of correct labels vs calibration error of the exact refit')
for a in (1,3,8):
    eta=1/(1+np.exp(-a*(4*x-2)))
    for c in (.2,.35,.5):                # keep (x,y) only if P(y|x) >= c
        k1=(eta>=c)*1.; k0=(1-eta>=c)*1.; q=eta*k1/(eta*k1+(1-eta)*k0); y=r.rand(n)<eta; d=np.where(y,1-k1,1-k0).mean()
        print(f' slope {a} cut {c}: deleted {d:.4f}  calibration error {L1(q,eta):.4f}')
print('Theorem 2: two worlds, same observed law')
eta=.1+.8*x; rho=.1; e2=(eta-rho)/(1-2*rho); print(' world A: true prob in [.1,.9], no noise. world B: true prob in [%.2f,%.2f], 10%% flips. max gap of observed law %.1e'%(e2.min(),e2.max(),abs((1-2*rho)*e2+rho-eta).max()))
d=pd.read_csv('results/gateDEV2.csv'); z=d[d.noise=='none']; e=z.pivot_table(index=['set','model'],columns='m',values='ece'); f=z.groupby(['set','model']).false_rm.mean(); g=e.cl-e.raw
print('DEV: ECE rise / deleted share, by learner (median)'); print((g/f)[f>.01].groupby('model').median().round(2).to_dict())
