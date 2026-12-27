"""LWCal implementation check (study/ext2/PLAN.md, part 2)."""
import sys; sys.path.insert(0,'pilot'); from core import *; import pandas as pd; from joblib import Parallel,delayed; from sklearn.datasets import make_classification
def ref(p,y,e=1e-9):   # Eqs. 1 and 2 written out independently of core.py
    l=-np.log(y*p+(1-y)*(1-p)); m=np.median(l); s=np.median(np.abs(l-m)); return np.clip(1/(1+np.exp((l-m)/(1.4826*s+e))),.05,1)
def one(d,s,r):
    X,y=make_classification(6000,12+4*(d%3),n_informative=5+d%4,n_redundant=2,class_sep=(.6,.9,1.3)[d//3],weights=[(.5,.6,.7)[d%3]],flip_y=0,random_state=d); g=np.random.RandomState(100*d+s); i=g.permutation(6000); a,b,c=i[:2400],i[2400:4000],i[4000:]
    z=np.where(g.rand(6000)<r,1-y,y); m=RandomForestClassifier(160,min_samples_leaf=2,n_jobs=1,random_state=s).fit(X[a],z[a]); p,q=m.predict_proba(X[b])[:,1],m.predict_proba(X[c])[:,1]
    w=ref(clip(p),z[b]); gap=abs(iso(p,z[b],w)(q)-lwcal(p,z[b])(q)).max()
    return [dict(data=d,seed=s,noise=r,m=n,gap=gap,**score(f(q),y[c])) for n,f in(('raw',lambda x:x),('iso',iso(p,z[b])),('lwcal',lwcal(p,z[b])))]
if __name__=='__main__':
    d=pd.DataFrame(sum(Parallel(8)(delayed(one)(a,s,r) for a in range(9) for s in range(3) for r in(0,.1,.2,.3,.4)),[])); d.to_csv('results/ext2/lwcal_check.csv',index=False); print('largest difference between the two versions',d.gap.max()); print(d.pivot_table(index='noise',columns='m',values=['ece','ll']).round(3).to_string())
