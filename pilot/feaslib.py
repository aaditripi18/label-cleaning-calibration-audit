"""DEV-only feasibility of the extra rivals and filters planned for the protocol. usage: feas.py jobs out.csv kinds seeds. Never reads TEST."""
import sys,json,time; sys.path.insert(0,'pilot'); from gate import *; from sklearn.neighbors import NearestNeighbors
from xgboost import XGBClassifier; from catboost import CatBoostClassifier; import gate
_m=gate.model
def model(k):
    if k=='xgb': return XGBClassifier(n_estimators=100,learning_rate=.05,max_depth=6,n_jobs=1,verbosity=0,random_state=0,tree_method='hist')
    if k=='cat': return CatBoostClassifier(iterations=100,learning_rate=.08,depth=6,thread_count=1,verbose=0,random_seed=0,allow_writing_files=False)
    return _m(k)
gate.model=model
_s=gate.S1
def S1(k,X,s):
    if k in('xgb','cat'):
        n=len(s); w=np.r_[s,1-s]; j=w>1e-3; return F1(k,np.r_[X,X][j],np.r_[np.ones(n,int),np.zeros(n,int)][j],w[j])
    return _s(k,X,s)
gate.S1=S1
def nll(p,y,w=None): q=np.clip(p,1e-3,1-1e-3); return np.average(-np.log(np.where(y==1,q,1-q)),weights=w)
def feas(f,nk,kind,seed):
    X,y,Xt,yt=load(f,seed,2500,3000); r=np.random.RandomState(1000+seed); n=len(y)
    pc=oof('lgb',X,y,folds(y,5,seed)) if nk=='bnd' else None; yn,fl=noise(y,pc,nk,r)
    Z=np.clip((X-X.mean(0))/(X.std(0)+1e-9),-10,10); Zt=np.clip((Xt-X.mean(0))/(X.std(0)+1e-9),-10,10)
    if kind=='lr': X,Xt=Z,Zt
    F=folds(yn,5,seed); out=[]
    def add(m,q,k=None):
        d=dict(set=os.path.basename(f)[:-4],noise=nk,model=kind,seed=seed,m=m,**score(q,yt))
        if k is not None: d.update(removed=(~k).mean(),false_rm=((~k)&~fl).mean())
        out.append(d)
    p=OOF(kind,X,yn,F); raw=F1(kind,X,yn)(Xt); add('raw',raw); add('clean',F1(kind,X,y)(Xt)); po=np.where(yn==1,p,1-p)
    def flt(nm,k):
        g=F1(kind,X[k],yn[k])(Xt); add(nm,g,k); return g
    k=f_cl(p,yn); cl=flt('cl',k); add('relabel',F1(kind,X,np.where(k,yn,1-yn))(Xt)); flt('half',po>=.5)
    I=NearestNeighbors(n_neighbors=6,n_jobs=1).fit(Z).kneighbors(Z,return_distance=False)[:,1:]; flt('enn',(yn[I]==yn[:,None]).mean(1)>=.5)
    r=np.random.RandomState(50+seed); A=r.choice(n,M,replace=False); T=np.zeros(n,bool); T[A]=1
    # audit-tuned share removed (0 to 50%), chosen by out-of-fold log loss on the audited true labels; audited rows keep their true label in training
    y2=np.where(T,y,yn)
    def tuned(nm,sc):
        sc=np.where(T,np.inf,sc); best=(9,0)
        for q in(0,.05,.1,.2,.3,.4):
            kk=sc>=np.sort(sc)[int(q*n)]; h=OOF(kind,X,y2,F,kk); best=min(best,(nll(h[A],y[A]),q))
        kk=sc>=np.sort(sc)[int(best[1]*n)]; g=F1(kind,X[kk],y2[kk])(Xt); add(nm,g,kk)
    tuned('tuned',po)
    c=iso(p[A],y[A]) if len(np.unique(y[A]))>1 else (lambda z:z); pc2=np.clip(c(p),0,1); tuned('caltuned',np.where(yn==1,pc2,1-pc2)+1e-6*po)
    add('lwcal',lwcal(p,yn)(raw))
    a=((yn[A]==1)&(y[A]==0)).sum()/max(1,(y[A]==0).sum()); b=((yn[A]==0)&(y[A]==1)).sum()/max(1,(y[A]==1).sum()); add('rates',np.clip((iso(p,yn)(raw)-a)/max(1-a-b,.1),0,1))
    q=platt(lg(np.c_[p,OOF(kind,X,yn,F,k)][A]),y[A]); add('stack',q(lg(np.c_[raw,cl])) if q else raw)
    I1,I0=np.where(~k)[0],np.where(k)[0]; m1=min(M//2,len(I1)); B=np.r_[r.choice(I1,m1,replace=False),r.choice(I0,M-m1,replace=False)]
    W=np.r_[np.full(m1,len(I1)/max(m1,1)),np.full(M-m1,len(I0)/(M-m1))]; W=W/W.mean(); h=p
    for _ in(1,2): u=errp(np.where(yn==1,h,1-h),yn,B,W,y); s=np.where(yn==1,1-u,u); h=gate.SO(kind,X,s,F)
    t=S1(kind,X,s)(Xt); add('prop',betaS(SG((lg(h)+lg(p))/2),s)(SG((lg(t)+lg(raw))/2)))
    return out
