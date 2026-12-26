import numpy as np,os,warnings
warnings.filterwarnings('ignore')
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
E=1e-4
def load(f,seed,ntr=6000,nte=4000):
    z=np.load(f); X=np.nan_to_num(z['X'].astype(np.float32),nan=-999.,posinf=1e9,neginf=-1e9); u,c=np.unique(z['y'],return_counts=True)
    y=(z['y']==u[np.argmin(c)]).astype(int); r=np.random.RandomState(seed); p=r.permutation(len(y)); m=min(ntr,int(.6*len(y))); p=p[:m+nte]
    return X[p[:m]],y[p[:m]],X[p[m:]],y[p[m:]]
def mk(kind,s=0):
    if kind=='lgb': return LGBMClassifier(n_estimators=100,learning_rate=.05,num_leaves=31,min_child_samples=20,n_jobs=1,verbose=-1,random_state=s)
    if kind=='rf': return RandomForestClassifier(150,min_samples_leaf=3,n_jobs=1,random_state=s)
    if kind=='lr': return make_pipeline(StandardScaler(),LogisticRegression(max_iter=300))
def fit(kind,X,y,s=0):
    if len(np.unique(y))<2:
        c=float(y[0]); return lambda Z:np.full(len(Z),c)
    m=mk(kind,s).fit(X,y); return lambda Z:m.predict_proba(Z)[:,1]
def folds(y,k,s): return list(StratifiedKFold(k,shuffle=True,random_state=s).split(np.zeros(len(y)),y))
def oof(kind,X,y,F,keep=None,s=0):
    p=np.zeros(len(y))
    for tr,te in F:
        if keep is not None: tr=tr[keep[tr]]
        p[te]=fit(kind,X[tr],y[tr],s)(X[te])
    return p
def noise(y,p,kind,r):
    """kind: none | sym## | asym (30% of positives missed, 5% of negatives) | bnd (15% overall, chance peaks where the clean model is unsure)"""
    if kind=='none': q=np.zeros(len(y))
    elif kind.startswith('sym'): q=np.full(len(y),int(kind[3:])/100)
    elif kind=='asym': q=np.where(y==1,.3,.05)
    elif kind=='bnd': w=np.minimum(p,1-p)+.02; q=np.minimum(.15*w/w.mean(),.5)
    f=r.rand(len(y))<q; return np.where(f,1-y,y),f
# ---- filters: each returns a boolean keep mask, from out-of-fold probabilities p of the observed labels
def f_cl(p,y):
    t1=p[y==1].mean(); t0=(1-p[y==0]).mean()          # confident learning, class thresholds, confident-joint off-diagonal
    a1=p>=t1; a0=(1-p)>=t0; lab=np.where(a1&a0,(p>=.5).astype(int),np.where(a1,1,np.where(a0,0,-1)))
    return ~((lab>=0)&(lab!=y))
def f_half(p,y): return np.where(y==1,p,1-p)>=.5      # classification filter
def clip(p): return np.clip(p,E,1-E)
lg=lambda p:np.log(clip(p)/(1-clip(p)))
def beta(p,y,w=None):
    q=clip(p); A=np.c_[np.log(q),-np.log(1-q)]
    if len(np.unique(y))<2: return lambda z:np.full(len(z),float(y[0]))
    m=LogisticRegression(C=1e4,max_iter=500).fit(A,y,sample_weight=w); return lambda z:m.predict_proba(np.c_[np.log(clip(z)),-np.log(1-clip(z))])[:,1]
def iso(p,y,w=None):
    m=IsotonicRegression(y_min=1e-3,y_max=1-1e-3,out_of_bounds='clip').fit(p,y,sample_weight=w); return m.predict
def lwcal(p,y):
    q=clip(p); l=-np.log(np.where(y==1,q,1-q)); m=np.median(l); s=np.median(abs(l-m)); w=np.clip(1/(1+np.exp((l-m)/(1.4826*s+1e-9))),.05,1); return iso(p,y,w)
COST=np.r_[.05,.1,.2,.3,.7,.8,.9,.95]
def score(p,y):
    p=np.asarray(p,float); q=np.clip(p,1e-3,1-1e-3); b=np.clip((p*15).astype(int),0,14)
    ece=sum(abs(y[b==k].mean()-p[b==k].mean())*(b==k).mean() for k in range(15) if (b==k).any())
    # expected cost at threshold c: false positive costs c, false negative costs 1-c
    cost=np.mean([np.where(p>=c,(1-y)*c,y*(1-c)).mean() for c in COST])
    return dict(acc=((p>=.5)==y).mean(),auc=roc_auc_score(y,p) if len(np.unique(p))>1 else .5,ll=-np.log(np.where(y==1,q,1-q)).mean(),brier=((p-y)**2).mean(),ece=ece,cost=cost)
