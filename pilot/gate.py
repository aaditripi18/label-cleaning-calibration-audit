"""Gate run for candidate A. usage: gate.py POOL seeds jobs out.csv    Audit budget 200 rows for every audited method."""
import sys,json,os,time; sys.path.insert(0,'pilot'); from core import *; import core
from sklearn.ensemble import RandomForestRegressor; from lightgbm import LGBMRegressor
import pandas as pd; from joblib import Parallel,delayed
M=200; SG=lambda z:1/(1+np.exp(-z))
def model(kind):
    if kind=='rf': return RandomForestClassifier(50,min_samples_leaf=3,max_samples=.5,n_jobs=1,random_state=0)
    if kind=='lr': return LogisticRegression(max_iter=300)
    return mk(kind)
def F1(kind,X,y,w=None):
    if len(np.unique(y))<2: c=float(y[0]); return lambda Z:np.full(len(Z),c)
    m=model(kind).fit(X,y,sample_weight=w); return lambda Z:m.predict_proba(Z)[:,1]
def OOF(kind,X,y,F,keep=None):
    p=np.zeros(len(y))
    for tr,te in F:
        if keep is not None: tr=tr[keep[tr]]
        p[te]=F1(kind,X[tr],y[tr])(X[te])
    return p
def S1(kind,X,s):                       # train on fractional labels
    if kind=='rf': m=RandomForestRegressor(50,min_samples_leaf=3,max_samples=.5,max_features='sqrt',n_jobs=1,random_state=0).fit(X,s); return lambda Z:np.clip(m.predict(Z),0,1)
    if kind=='lgb': m=LGBMRegressor(objective='cross_entropy',n_estimators=100,learning_rate=.05,num_leaves=31,min_child_samples=20,n_jobs=1,verbose=-1,random_state=0).fit(X,s); return lambda Z:np.clip(m.predict(Z),0,1)
    n=len(s); w=np.r_[s,1-s]; k=w>1e-3; return F1(kind,np.r_[X,X][k],np.r_[np.ones(n,int),np.zeros(n,int)][k],w[k])
def betaS(o,s):                         # beta calibration map fitted to fractional labels
    q=clip(o); A=np.c_[np.log(q),-np.log(1-q)]; n=len(s); m=LogisticRegression(C=1e4,max_iter=500).fit(np.r_[A,A],np.r_[np.ones(n),np.zeros(n)],sample_weight=np.r_[s,1-s]+1e-9)
    return lambda z:m.predict_proba(np.c_[np.log(clip(z)),-np.log(1-clip(z))])[:,1]
def SO(kind,X,s,F):
    q=np.zeros(len(s))
    for tr,te in F: q[te]=S1(kind,X[tr],s[tr])(X[te])
    return q
def platt(o,y,w=None):
    if len(np.unique(y))<2: return None
    m=LogisticRegression(C=1.,max_iter=500).fit(o,y,sample_weight=w); return lambda t:m.predict_proba(t)[:,1]
def errp(po,yn,B,W,y):                  # P(observed label is wrong), from the audited rows
    e=(y[B]!=yn[B]).astype(int); Z=np.c_[lg(po),yn,yn*lg(po)]
    u=np.full(len(yn),.5/len(B)) if e.sum()==0 else np.ones(len(yn)) if e.all() else LogisticRegression(C=1.,max_iter=500).fit(Z[B],e,sample_weight=W).predict_proba(Z)[:,1]
    u=u.copy(); u[B]=e; return u
def cell(f,nk,kind,seed):
    X,y,Xt,yt=load(f,seed); r=np.random.RandomState(1000+seed); n=len(y)
    pc=oof('lgb',X,y,folds(y,5,seed)) if nk=='bnd' else None
    yn,fl=noise(y,pc,nk,r)
    if kind=='lr': mu,sd=X.mean(0),X.std(0)+1e-9; X=np.clip((X-mu)/sd,-10,10); Xt=np.clip((Xt-mu)/sd,-10,10)
    F=folds(yn,5,seed); out=[]; info={}
    def add(m,q): out.append(dict(set=os.path.basename(f)[:-4],noise=nk,model=kind,seed=seed,m=m,**score(q,yt),**info))
    p=OOF(kind,X,yn,F); raw=F1(kind,X,yn)(Xt); k=f_cl(p,yn); info=dict(removed=(~k).mean(),false_rm=((~k)&~fl).mean())
    add('raw',raw); add('clean',F1(kind,X,y)(Xt) if nk!='none' else raw)
    cl=F1(kind,X[k],yn[k])(Xt); ocl=OOF(kind,X,yn,F,k); add('cl',cl); kr=np.random.RandomState(7+seed).permutation(k); add('random',F1(kind,X[kr],yn[kr])(Xt)); add('cl+iso',iso(ocl,yn)(cl))
    r=np.random.RandomState(50+seed); A=r.choice(n,M,replace=False)
    for nm,t,o in(('raw+platt',raw[:,None],p[:,None]),('cl+platt',cl[:,None],ocl[:,None]),('stack',np.c_[raw,cl],np.c_[p,ocl])):
        q=platt(lg(o[A]),y[A]); add(nm,q(lg(t)) if q else t[:,0])
    a=((yn[A]==1)&(y[A]==0)).sum()/max(1,(y[A]==0).sum()); b=((yn[A]==0)&(y[A]==1)).sum()/max(1,(y[A]==1).sum()); add('rates',np.clip((iso(p,yn)(raw)-a)/max(1-a-b,.1),0,1))
    # IRBL (importance reweighting for biquality learning): trusted model over untrusted model, at the observed label
    T=np.zeros(n,bool); T[A]=1; y2=np.where(T,y,yn)
    gT=F1(kind,X[A],y[A])(X) if kind!='lgb' else F1('rf',X[A],y[A])(X); w=np.clip(np.where(yn==1,gT,1-gT)/clip(np.where(yn==1,p,1-p)),0,10); w[T]=1
    add('irbl',F1(kind,X,y2,w)(Xt))
    # proposed: stratified audit, error probability, correction in expectation, two rounds, isotonic map on corrected labels
    I1,I0=np.where(~k)[0],np.where(k)[0]; m1=min(M//2,len(I1)); B=np.r_[r.choice(I1,m1,replace=False),r.choice(I0,M-m1,replace=False)]
    W=np.r_[np.full(m1,len(I1)/max(m1,1)),np.full(M-m1,len(I0)/(M-m1))]; W=W/W.mean(); h=p
    for _ in(1,2):
        u=errp(np.where(yn==1,h,1-h),yn,B,W,y); s=np.where(yn==1,1-u,u); h=SO(kind,X,s,F)
    t=S1(kind,X,s)(Xt); add('corr_only',betaS(h,s)(t)); add('raw_map',betaS(p,s)(raw))      # ablations
    add('prop',betaS(SG((lg(h)+lg(p))/2),s)(SG((lg(t)+lg(raw))/2)))
    q=platt(lg(ocl[B])[:,None],y[B],W); add('cl+platt_str',q(lg(cl)[:,None]) if q else cl)     # ablation: baseline given the same stratified audit
    return out
if __name__=='__main__':
    D=json.load(open('pilot/SPLIT.json'))[sys.argv[1]]; t=time.time(); ks=sys.argv[5].split(',') if len(sys.argv)>5 else ['rf','lgb','lr']
    J=[(f,n,k,int(s)) for k in ks for s in sys.argv[2].split(',') for f in D for n in('none','sym10','sym20','asym','bnd')]
    R=Parallel(int(sys.argv[3]),batch_size=1)(delayed(cell)(*j) for j in J); pd.DataFrame([x for r in R for x in r]).to_csv(sys.argv[4],index=False); print(len(J),'cells',round(time.time()-t),'s')
