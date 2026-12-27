"""Exploratory extensions. usage: ext.py STAGE jobs [part parts]. The locked study code is imported unchanged; only its loader and score table are wrapped."""
import sys,os,json,time,traceback; sys.path[:0]=[p for p in('pilot','study','study/ext') if p not in sys.path]
import types
class _No:                                     # CatBoost could not be loaded when the extensions were run (26 December 2026), so they use four learners
    def __init__(s,**k): raise RuntimeError('CatBoost is not used in the extensions')
_c=types.ModuleType('catboost'); _c.CatBoostClassifier=_No; sys.modules['catboost']=_c
import study as S; from study import *; LEARN=('lr','rf','lgb','xgb'); from scipy.optimize import minimize
OUT='results/ext/'; X0=json.load(open('study/ext/EXT.json')); _get,_score=S.get,S.score
# ---- loaders
def human(src):
    import torch; from torch.serialization import safe_globals; import numpy._core.multiarray as MA
    with safe_globals([(MA._reconstruct,'numpy.core.multiarray._reconstruct'),np.ndarray,np.dtype]+[type(np.dtype(t)) for t in('int64','int32','uint8')]): z=torch.load({'c10':'data_real/cifar10n/CIFAR-10_human.pt','c100':'data_real/cifar100n/CIFAR-100_human.pt'}[src],weights_only=True)
    if src=='c10': return np.array(z['clean_label']),{k:np.array(z[k+'_label' if k!='aggre' else 'aggre_label']) for k in('aggre','worse')}|{f'random{i}':np.array(z[f'random_label{i}']) for i in(1,2,3)}
    return np.array(z['clean_coarse_label']),{'coarse':np.array(z['noisy_coarse_label'])}
def feats(src): return np.load({'c10':'data_real/cifar10/features.npz','c100':'data_real/cifar100/features.npz'}[src])['X']
def cached(q,f):
    if not os.path.exists(q): os.makedirs(os.path.dirname(q),exist_ok=True); t=q+f'.{os.getpid()}.npz'; np.savez(t,**f()); os.replace(t,q)
    return np.load(q)
def split(n,seed,ntr,nte): p=np.random.RandomState(seed).permutation(n); m=min(ntr,int(.6*n)); p=p[:m+nte]; return p[:m],p[m:]
def load_img(o,seed,ntr=6000,nte=4000):
    """Pair of classes with a given (human) label version. Same rule and reductions as the locked real-error loader. Returns every label version for the training rows."""
    def mk():
        from sklearn.decomposition import PCA
        c,L=human(o['src']); two=lambda v:(v==o['a'])|(v==o['b']); need=o.get('need',[o['lab']]); s=np.where(two(c)&np.all([two(L[k]) for k in need],0))[0]; y=(c[s]==o['b']).astype(int); flip=y.mean()>.5
        a,b=split(len(s),seed,ntr,nte); x=feats(o['src'])[s]; r=PCA(50,random_state=0).fit(x[a]); d=dict(A=r.transform(x[a]).astype('f4'),B=r.transform(x[b]).astype('f4'),ya=(1-y if flip else y)[a],yb=(1-y if flip else y)[b])
        for k in need: v=(L[k][s]==o['b']).astype(int); d['L_'+k]=(1-v if flip else v)[a]
        return d
    return cached(f"data_ext/tasks/{o['name']}_{seed}_{ntr}.npz",mk)
def fillmed(a,b): m=np.nan_to_num(np.nanmedian(a,0)); return np.where(np.isnan(a),m,a),np.where(np.isnan(b),m,b)
def load_nat(o,seed,ntr=6000,nte=4000):
    z=np.load(o['path'],allow_pickle=True); X=z['X'].astype('f4'); u,y=np.unique(z['y'],return_inverse=True)
    if len(u)==2 and y.mean()>.5: y=1-y
    a,b=split(len(y),seed,ntr,nte); A,B=fillmed(X[a],X[b]); return A.astype('f4'),y[a],B.astype('f4'),y[b],None
def get2(pool,o,seed,*k):
    if pool=='NATB': return load_nat(o,seed,*k)
    if pool=='HUMAN': z=load_img(o,seed,*k); return z['A'],z['ya'],z['B'],z['yb'],z['L_'+o['lab']]
    return _get(pool,o,seed,*k)
# ---- extra measures next to the locked ones
def score2(p,y):
    d=_score(p,y); p=np.asarray(p,float); l=lambda e:-np.log(np.where(y==1,np.clip(p,e,1-e),1-np.clip(p,e,1-e))).mean()
    o=np.argsort(p,kind='stable'); d['ece_ad']=sum(abs(y[i].mean()-p[i].mean())*len(i)/len(y) for i in np.array_split(o,15)); d['ll4'],d['ll2']=l(1e-4),l(1e-2)
    z=np.clip(p,1e-3,1-1e-3); z=np.log(z/(1-z))[:,None]
    if len(np.unique(p))>1: m=LogisticRegression(C=1e6,max_iter=1000).fit(z,y); d['slope'],d['icept']=m.coef_[0,0],m.intercept_[0]
    else: d['slope']=d['icept']=np.nan
    b=np.clip((p*15).astype(int),0,14); d['bins']=json.dumps([[int((b==k).sum()),round(float(p[b==k].sum()),3),int(y[b==k].sum())] for k in range(15)]); return d
S.get,S.score=get2,score2
# ---- shared start of a binary cell (the same draws as the locked cell)
class D: pass
def prep(pool,o,nk,kind,seed,cap=(6000,4000)):
    d=D(); X,d.y,Xt,d.yt,given=get2(pool,o,seed,*cap); r=np.random.RandomState(1000+seed); n=d.n=len(d.y); d.kind=kind; d.seed=seed
    if given is not None: d.yn=given; d.fl=given!=d.y
    else: d.yn,d.fl=noise(d.y,oof('lgb',X,d.y,folds(d.y,5,seed)) if nk=='bnd' else None,nk,r)
    mu,sd=X.mean(0),X.std(0)+1e-9; d.Z=np.clip((X-mu)/sd,-10,10); Zt=np.clip((Xt-mu)/sd,-10,10); d.X,d.Xt=(d.Z,Zt) if kind=='lr' else (X,Xt)
    d.F=folds(d.yn,5,seed); d.p=OOF(kind,d.X,d.yn,d.F); d.raw=F1(kind,d.X,d.yn)(d.Xt); d.po=np.where(d.yn==1,d.p,1-d.p); d.k=f_cl(d.p,d.yn); d.cl=F1(kind,d.X[d.k],d.yn[d.k])(d.Xt); return d
def strat(k,M,r):
    I1,I0=np.where(~k)[0],np.where(k)[0]; m1=min(M//2,len(I1)); B=np.r_[r.choice(I1,m1,replace=False),r.choice(I0,M-m1,replace=False)]; W=np.r_[np.full(m1,len(I1)/max(m1,1)),np.full(M-m1,len(I0)/(M-m1))]; return B,W/W.mean()
def repair(d,B,W,ya,em=None,avg=(True,)):
    h=d.p
    for _ in(1,2):
        po=np.where(d.yn==1,h,1-h); u=errp(po,d.yn,B,W,ya) if em is None else em(po,B,W,ya); s=np.where(d.yn==1,1-u,u); h=gate.SO(d.kind,d.X,s,d.F)
    t=gate.S1(d.kind,d.X,s)(d.Xt); return [betaS(SG((lg(h)+lg(d.p))/2),s)(SG((lg(t)+lg(d.raw))/2)) if a else betaS(h,s)(t) for a in avg],s,u
def stack(d,ocl,A,ya): g=platt(lg(np.c_[d.p,ocl][A]),ya[A]); return g(lg(np.c_[d.raw,d.cl])) if g else d.raw
def irbl(d,A,ya):
    T=np.zeros(d.n,bool); T[A]=1; g=F1(d.kind if d.kind!='lgb' else 'rf',d.X[A],ya[A])(d.X); v=np.clip(np.where(d.yn==1,g,1-g)/clip(d.po),0,10); v[T]=1; return F1(d.kind,d.X,np.where(T,ya,d.yn),v)(d.Xt),g
def tuned(d,A,ya):
    T=np.zeros(d.n,bool); T[A]=1; y2=np.where(T,ya,d.yn); sc=np.where(T,np.inf,d.po); best=(9,0)
    for q in(0,.05,.1,.2,.3,.4): kk=sc>=np.sort(sc)[int(q*d.n)]; h=OOF(d.kind,d.X,y2,d.F,kk); best=min(best,(nll(h[A],ya[A]),q))
    kk=sc>=np.sort(sc)[int(best[1]*d.n)]; return F1(d.kind,d.X[kk],y2[kk])(d.Xt)
def auc(s,f): return roc_auc_score(f,s) if 0<f.sum()<len(f) else np.nan
# ---- error models
def emodels(d,A,ya):
    n=d.n; sel={}
    def cvloss(fit,F,e,W):
        q=np.zeros(len(e)); K=StratifiedKFold(min(5,max(2,min(e.sum(),(1-e).sum()))),shuffle=True,random_state=0) if min(e.sum(),(1-e).sum())>=2 else None
        if K is None: return np.nan
        for tr,te in K.split(F,e): q[te]=fit(F[tr],e[tr],W[tr])(F[te])
        return nll(q,e,W)
    lr=lambda C:(lambda F,e,w:(lambda m:(lambda G:m.predict_proba(G)[:,1]))(LogisticRegression(C=C,max_iter=1000).fit(F,e,sample_weight=w)))
    rf=lambda F,e,w:(lambda m:(lambda G:m.predict_proba(G)[:,1]))(RandomForestClassifier(300,min_samples_leaf=5,max_features='sqrt',n_jobs=1,random_state=0).fit(F,e,sample_weight=w))
    def model(name):
        def em(po,B,W,ya):
            e=(ya[B]!=d.yn[B]).astype(int); core=np.c_[lg(po),d.yn,d.yn*lg(po)]
            if e.sum()<2 or (1-e).sum()<2: return errp(po,d.yn,B,W,ya)
            if name=='base': G,fit=core,lr(1.)
            else:
                c=(core-core.mean(0))/(core.std(0)+1e-9)
                if name=='trust':
                    g=np.zeros(n); yb=ya[B]                 # trusted model: out of fold on the audited rows
                    if min(yb.sum(),(1-yb).sum())<5: return errp(po,d.yn,B,W,ya)
                    kd=d.kind if d.kind!='lgb' else 'rf'; g[:]=F1(kd,d.X[B],yb,W)(d.X)
                    for tr,te in StratifiedKFold(5,shuffle=True,random_state=0).split(B,yb): g[B[te]]=F1(kd,d.X[B[tr]],yb[tr],W[tr])(d.X[B[te]])
                    t=lg(np.where(d.yn==1,g,1-g)); G,fit=np.c_[core,t],lr(1.)
                elif name=='feat':
                    G=np.c_[c,d.Z]; L=[(cvloss(lr(C),G[B],e,W),C) for C in(.001,.003,.01,.03,.1,.3)]; fit=lr(min(L)[1])
                elif name=='forest': G,fit=np.c_[core,d.Z],rf
            sel[name]=cvloss(fit,G[B],e,W); u=np.clip(fit(G[B],e,W)(G),0,1).copy(); u[B]=e; return u
        return em
    return {k:model(k) for k in('base','feat','trust','forest')},sel
def em_cell(pool,o,nk,kind,seed):
    d=prep(pool,o,nk,kind,seed); r=np.random.RandomState(50+seed); A=r.choice(d.n,200,replace=False); B,W=strat(d.k,200,r); ya=d.y; out=[]
    info=dict(noise_rate=d.fl.mean(),flag_prec=(~d.k&d.fl).sum()/max(1,(~d.k).sum()),flag_rec=(~d.k&d.fl).sum()/max(1,d.fl.sum()),learned=(d.po[d.fl]>.5).mean() if d.fl.any() else np.nan,skew=abs(d.yn[d.fl].mean()-.5)*2 if d.fl.any() else np.nan,auc_po=auc(-d.po,d.fl))
    add=lambda m,q,**k:out.append(dict(pool=pool,set=nm(o),noise=nk,model=kind,seed=seed,m=m,**{a:b for a,b in score2(q,d.yt).items() if a!='bins'},**info,**k))
    add('raw',d.raw); add('cl',d.cl); q,g=irbl(d,A,ya); add('irbl',q,auc_u=auc(-np.where(d.yn==1,g,1-g),d.fl)); rest=np.ones(d.n,bool); rest[B]=0
    ms,sel=emodels(d,A,ya); res={}
    for nme,em in ms.items():
        (a,b),s,u=repair(d,B,W,ya,em,(True,False)); res[nme]=b; k=dict(auc_u=auc(u[rest],d.fl[rest]),serr=abs(s-d.y)[rest].mean(),cv=sel.get(nme,np.nan))
        if nme=='base': add('prop',a,**k)
        add('na_'+nme,b,**k)
    c=min(res,key=lambda k:(sel.get(k,9) if sel.get(k,9)==sel.get(k,9) else 9)); add('na_chosen',res[c],chosen=c); return out
# ---- detectors
def aum(d):
    if d.kind=='lgb': m=gate.model('lgb').fit(d.X,d.yn); f=[m.predict(d.X,raw_score=True,num_iteration=t) for t in range(10,101,10)]; q=m.predict_proba(d.X)[:,1]
    elif d.kind=='xgb': m=gate.model('xgb').fit(d.X,d.yn); f=[m.predict(d.X,output_margin=True,iteration_range=(0,t)) for t in range(10,101,10)]; q=m.predict_proba(d.X)[:,1]
    else:
        from sklearn.linear_model import SGDClassifier
        m=SGDClassifier(loss='log_loss',alpha=1e-3,random_state=0); f=[]; r=np.random.RandomState(0)
        for _ in range(20): i=r.permutation(d.n); m.partial_fit(d.X[i],d.yn[i],classes=[0,1]); f.append(m.decision_function(d.X))
        q=F1('lr',d.X,d.yn)(d.X)
    return np.where(d.yn==1,1,-1)*np.mean(f,0),np.where(d.yn==1,q,1-q)
def det_cell(pool,o,nk,kind,seed):
    d=prep(pool,o,nk,kind,seed); out=[]; am,ins=aum(d); N=(~d.k).sum(); R=int(d.fl.sum()); tie=1e-9*d.po
    def add(m,q,**k): out.append(dict(pool=pool,set=nm(o),noise=nk,model=kind,seed=seed,m=m,**{a:b for a,b in score2(q,d.yt).items() if a!='bins'},noise_rate=d.fl.mean(),**k))
    add('raw',d.raw); add('cl',d.cl,prec=(~d.k&d.fl).sum()/max(1,N),false_rm=(~d.k&~d.fl).mean()); K=dict(cl=d.k)
    for m,sc in(('oof',d.po),('small',ins+tie),('aum',am+tie)):
        for tag,c in(('',N),('_rate',R)):
            z=np.ones(d.n,bool); z[np.argsort(sc,kind='stable')[:c]]=0; add(m+tag,F1(kind,d.X[z],d.yn[z])(d.Xt),prec=(~z&d.fl).sum()/max(1,c),false_rm=(~z&~d.fl).mean(),det_auc=auc(-sc,d.fl))
            if not tag: K[m]=z
    for m,z in K.items(): r=np.random.RandomState(50+seed); r.choice(d.n,200,replace=False); B,W=strat(z,200,r); add('prop_'+m,repair(d,B,W,d.y)[0][0])
    return out
# ---- audit size and quality
def aud_cell(pool,o,nk,kind,seed,rep):
    d=prep(pool,o,nk,kind,seed); out=[]; ocl=OOF(kind,d.X,d.yn,d.F,d.k)
    def add(m,q,M,w,t): out.append(dict(pool=pool,set=nm(o),noise=nk,model=kind,seed=seed,rep=rep,M=M,wrong=w,type=t,m=m,**{a:b for a,b in score2(q,d.yt).items() if a!='bins'}))
    add('raw',d.raw,0,0,'-'); add('cl',d.cl,0,0,'-'); w0=np.minimum(d.p,1-d.p)+.02
    for j,(M,w,t) in enumerate([(m,0.,'none') for m in(25,50,100,150,200,400,800)]+[(200,e,t) for t in('random','unsure') for e in(.01,.025,.05,.1,.15)]):
        m=min(M,d.n//2); r=np.random.RandomState(7000+100*seed+rep); q=np.full(d.n,w) if t!='unsure' else np.minimum(w*w0/w0.mean(),.5); ya=np.where(r.rand(d.n)<q,1-d.y,d.y); A=r.choice(d.n,m,replace=False); B,W=strat(d.k,m,r)
        (a,b),_,_=repair(d,B,W,ya,None,(True,False)); add('prop',a,M,w,t); add('no_avg',b,M,w,t); add('stack',stack(d,ocl,A,ya),M,w,t); add('tuned',tuned(d,A,ya),M,w,t); add('irbl',irbl(d,A,ya)[0],M,w,t)
    return out
def haud_cell(pool,o,nk,kind,seed):
    d=prep(pool,o,nk,kind,seed); z=load_img(o,seed); out=[]; ocl=OOF(kind,d.X,d.yn,d.F,d.k)
    for w in('truth','aggre','random2','random3'):
        ya=d.y if w=='truth' else z['L_'+w]; r=np.random.RandomState(50+seed); A=r.choice(d.n,200,replace=False); B,W=strat(d.k,200,r); (a,b),_,_=repair(d,B,W,ya,None,(True,False))
        for m,q in(('raw',d.raw),('cl',d.cl),('prop',a),('no_avg',b),('stack',stack(d,ocl,A,ya)),('tuned',tuned(d,A,ya)),('irbl',irbl(d,A,ya)[0])): out.append(dict(pool=pool,set=nm(o),model=kind,seed=seed,auditor=w,m=m,**{k:v for k,v in score2(q,d.yt).items() if k!='bins'},noise_rate=d.fl.mean(),audit_err=(ya!=d.y).mean(),audit_err_flagged=(ya!=d.y)[B[:100]].mean(),audit_err_shared=((ya!=d.y)&d.fl).sum()/max(1,(ya!=d.y).sum())))
    return out
# ---- multiclass
class MC:
    def __init__(s,kind,K): s.kind=kind; s.K=K
    def fit(s,X,y,w=None):
        c=np.unique(y); m=(RandomForestClassifier(50,min_samples_leaf=3,max_samples=.5,n_jobs=1,random_state=0) if s.kind=='rf' else LogisticRegression(max_iter=300) if s.kind=='lr' else LGBMClassifier(n_estimators=60,learning_rate=.1,num_leaves=15,min_child_samples=20,n_jobs=1,verbose=-1,random_state=0)).fit(X,y,sample_weight=w)
        def f(Z): q=np.zeros((len(Z),s.K)); q[:,c]=m.predict_proba(Z); return nz(q)
        return f
    def soft(s,X,T):
        if s.kind=='rf': m=RandomForestRegressor(50,min_samples_leaf=3,max_samples=.5,max_features='sqrt',n_jobs=1,random_state=0).fit(X,T); return lambda Z:nz(m.predict(Z))
        i,j=np.where(T>.01); return s.fit(X[i],j,T[i,j])
def nz(q): q=np.clip(q,1e-4,1); return q/q.sum(1,keepdims=True)
def temp(P,T,w=None,bias=True):                # log q = a log p + b, fitted to (fractional) targets T
    L=[np.log(q) for q in(P if isinstance(P,list) else [P])]; n,K=L[0].shape; w=np.ones(n)/n if w is None else w/w.sum(); J=len(L)
    def f(t):
        z=sum(t[i]*L[i] for i in range(J))+(t[J:] if bias else 0); z=z-z.max(1,keepdims=True); q=np.exp(z); q/=q.sum(1,keepdims=True); g=(q-T)*w[:,None]; reg=1e-2*(t[J:]**2).sum() if bias else 0
        return -(w[:,None]*T*np.log(q+1e-12)).sum()+reg,np.r_[[(g*l).sum() for l in L],g.sum(0)+2e-2*t[J:] if bias else []]
    t=minimize(f,np.r_[np.full(J,1/J),np.zeros(K if bias else 0)],jac=True,method='L-BFGS-B').x
    def ap(Q): z=sum(t[i]*np.log(q) for i,q in enumerate(Q if isinstance(Q,list) else [Q]))+(t[J:] if bias else 0); z=z-z.max(1,keepdims=True); q=np.exp(z); return nz(q/q.sum(1,keepdims=True))
    return ap
def mscore(q,y):
    n=len(y); r=np.clip(q,1e-3,1); r=r/r.sum(1,keepdims=True); c=q.max(1); h=q.argmax(1)==y; b=np.clip((c*15).astype(int),0,14); Y=np.eye(q.shape[1])[y]
    return dict(acc=h.mean(),ll=-np.log(r[np.arange(n),y]).mean(),brier=((q-Y)**2).sum(1).mean(),ece=sum(abs(h[b==k].mean()-c[b==k].mean())*(b==k).mean() for k in range(15) if (b==k).any()),cwece=np.mean([sum(abs(Y[i,j].mean()-q[i,j].mean())*len(i)/n for i in np.array_split(np.argsort(q[:,j]),15)) for j in range(q.shape[1])]))
def load_mc(o,seed):
    if o.get('src') in('c10','c100'):
        def mk():
            from sklearn.decomposition import PCA
            c,L=human(o['src']); a,b=split(len(c),seed,6000,4000); x=feats(o['src']); r=PCA(50,random_state=0).fit(x[a]); return dict(A=r.transform(x[a]).astype('f4'),B=r.transform(x[b]).astype('f4'),ya=c[a],yb=c[b],yn=L[o['lab']][a])
        z=cached(f"data_ext/tasks/{o['name']}_{seed}.npz",mk); return z['A'],z['ya'],z['B'],z['yb'],z['yn']
    return load_nat(o,seed)
def mc_cell(pool,o,nk,kind,seed):
    X,y,Xt,yt,yn=load_mc(o,seed); n=len(y); K=int(max(y.max(),yt.max()))+1; r=np.random.RandomState(1000+seed); I=np.arange(n)
    if yn is None: q=0 if nk=='none' else int(nk[-2:])/100; f=r.rand(n)<q; yn=np.where(f,(y+(1 if nk.startswith('pair') else r.randint(1,K,n)))%K,y)
    fl=yn!=y; mu,sd=X.mean(0),X.std(0)+1e-9
    if kind=='lr': X,Xt=np.clip((X-mu)/sd,-10,10),np.clip((Xt-mu)/sd,-10,10)
    F=folds(yn,5,seed); M=MC(kind,K); out=[]
    def oo(lab,keep=None,T=None):
        P=np.zeros((n,K))
        for tr,te in F:
            if keep is not None: tr=tr[keep[tr]]
            P[te]=(M.fit(X[tr],lab[tr]) if T is None else M.soft(X[tr],T[tr]))(X[te])
        return P
    def add(m,q,k=None): out.append(dict(pool=pool,set=o['name'],noise=nk,model=kind,seed=seed,m=m,K=K,noise_rate=fl.mean(),**mscore(q,yt),removed=np.nan if k is None else (~k).mean(),false_rm=np.nan if k is None else (~k&~fl).mean()))
    P=oo(yn); raw=M.fit(X,yn)(Xt); po=P[I,yn]; add('raw',raw); add('clean',M.fit(X,y)(Xt)); amb=np.mean(1-P.max(1))
    th=np.array([P[yn==j,j].mean() if (yn==j).any() else 1 for j in range(K)]); C=np.where(P>=th,P,-1); lab=np.where(C.max(1)>0,C.argmax(1),-1); k=~((lab>=0)&(lab!=yn)); cl=M.fit(X[k],yn[k])(Xt); ocl=oo(yn,k); add('cl',cl,k)
    kr=np.random.RandomState(7+seed).permutation(k); add('random',M.fit(X[kr],yn[kr])(Xt),kr)
    r=np.random.RandomState(50+seed); A=r.choice(n,200,replace=False); T=np.zeros(n,bool); T[A]=1; y2=np.where(T,y,yn); YA=np.eye(K)[y[A]]; sc=np.where(T,np.inf,po); best=(99,0)
    for q in(0,.05,.1,.2,.3,.4): kk=sc>=np.sort(sc)[int(q*n)]; h=oo(y2,kk); best=min(best,(-np.log(np.clip(h[A,y[A]],1e-3,1)).mean(),q))
    kk=sc>=np.sort(sc)[int(best[1]*n)]; add('tuned',M.fit(X[kk],y2[kk])(Xt),kk); add('raw+ts',temp(P[A],YA,bias=False)(raw)); add('cl+ts',temp(ocl[A],YA,bias=False)(cl)); add('stack',temp([P[A],ocl[A]],YA)([raw,cl]))
    g=MC(kind if kind!='lgb' else 'rf',K).fit(X[A],y[A])(X); v=np.clip(g[I,yn]/np.clip(po,1e-4,1),0,10); v[T]=1; add('irbl',M.fit(X,y2,v)(Xt))
    B,W=strat(k,200,r); e=(y[B]!=yn[B]).astype(int); h=P
    for _ in(1,2):
        a=np.clip(h[I,yn],1e-4,1-1e-4); o2=h.copy(); o2[I,yn]=0; G=np.c_[np.log(a/(1-a)),np.log(np.clip(o2.max(1),1e-4,1))]
        u=np.full(n,.5/200) if e.sum()==0 else np.ones(n) if e.all() else LogisticRegression(C=1.,max_iter=500).fit(G[B],e,sample_weight=W).predict_proba(G)[:,1]
        S_=o2/np.clip(o2.sum(1,keepdims=True),1e-9,None)*u[:,None]; S_[I,yn]=1-u; S_[B]=np.eye(K)[y[B]]; h=oo(None,T=S_)
    t=M.soft(X,S_)(Xt); mix=lambda a,b:nz(np.exp((np.log(a)+np.log(b))/2)); add('prop',temp(mix(h,P),S_)(mix(t,raw))); add('no_avg',temp(h,S_)(t)); return out
# ---- cost, one core
def cost_cell(pool,o,nk,kind,seed):
    out=[]; d=prep(pool,o,nk,kind,seed); T=time.perf_counter; r=np.random.RandomState(50); A=r.choice(d.n,200,replace=False); B,W=strat(d.k,200,r)
    def tm(f): t=T(); f(); return T()-t
    fit1=tm(lambda:F1(kind,d.X,d.yn)(d.Xt)); flag=tm(lambda:f_cl(OOF(kind,d.X,d.yn,d.F),d.yn)); dele=tm(lambda:F1(kind,d.X[d.k],d.yn[d.k])(d.Xt)); ocl=[0]; stk=tm(lambda:ocl.__setitem__(0,OOF(kind,d.X,d.yn,d.F,d.k)))+tm(lambda:stack(d,ocl[0],A,d.y)); tu=tm(lambda:tuned(d,A,d.y)); ir=tm(lambda:irbl(d,A,d.y)); rp=tm(lambda:repair(d,B,W,d.y)); na=tm(lambda:repair(d,B,W,d.y,None,(False,))); clean=fit1
    am=tm(lambda:aum(d)) if kind in('lr','lgb','xgb') else np.nan
    for m,fits,s in(('raw',1,fit1),('cl',6,flag+dele),('small_loss',2,fit1+dele),('aum',2,am+dele),('stack',12,flag+fit1+dele+stk),('tuned',36,flag+tu),('irbl',7,flag+ir),('prop',17,flag+fit1+rp),('no_avg',16,flag+na)): out.append(dict(set=nm(o),model=kind,n=d.n,m=m,fits=fits,sec=s))
    return out
# ---- jobs
def locked(pool,o,nk,kind,seed,only=None): return S.cell(pool,o,nk,kind,seed,200,0.,only)
def tasks_h():
    f='study/ext/HUMAN.json'
    if not os.path.exists(f):
        from real_tasks import pairs; R=[t for t in json.load(open('study/REAL.json')) if t['src']=='cifar10n']; L=[dict(name=f"{t['name']}_{k}",src='c10',a=t['a'],b=t['b'],lab=k) for t in R for k in('aggre','random1','random2','random3','worse')]
        c,n=human('c100'); L+=[dict(name=f'c100_{i}',src='c100',a=int(u),b=int(v),lab='coarse',rows=s,wrong=e) for i,(u,v,s,e) in enumerate(pairs(c,n['coarse']))]; json.dump(L,open(f,'w'),indent=1)
    return json.load(open(f))
def jobs2(st):
    N,K=X0['binary'],X0['multiclass']; R=json.load(open('study/REAL.json')); H=tasks_h() if st in('HUMAN','EM','HAUD') else []
    if st=='NATB': return [(locked,'NATB',o,n,k,s) for s in range(3) for o in N for n in NOISE for k in LEARN]
    if st=='CALIB': q=('clean','stack','irbl','cl+platt','no_avg'); return [(locked,'FRESH',o,n,k,0,q) for o in fresh() for n in NOISE for k in LEARN]+[(locked,'REAL',o,'human',k,s,q) for s in range(5) for o in R for k in LEARN]
    if st=='HUMAN': return [(locked,'HUMAN',o,'human',k,s) for s in range(3) for o in H for k in LEARN]
    if st=='EM': return [(em_cell,'REAL',o,'human',k,s) for s in range(3) for o in R for k in LEARN]+[(em_cell,'HUMAN',o,'human',k,s) for s in range(3) for o in H if o['src']=='c100' for k in LEARN]+[(em_cell,'NATB',o,n,k,s) for s in range(2) for o in N for n in('sym20','asym','bnd') for k in('rf','lgb')]
    if st=='DET': return [(det_cell,'FRESH',o,n,k,s) for s in range(2) for o in fresh() for n in NOISE for k in('lr','lgb','xgb')]+[(det_cell,'REAL',o,'human',k,s) for s in range(3) for o in R for k in('lr','lgb','xgb')]
    if st=='AUD': return [(aud_cell,'FRESH',o,'sym20',k,s,q) for s in range(3) for q in range(3) for o in fresh()[:12] for k in('rf','lgb')]
    if st=='HAUD': return [(haud_cell,'HUMAN',dict(o,name=o['name'][:6]+'_audit',need=['random1','random2','random3','aggre']),'human',k,s) for s in range(3) for o in H if o['src']=='c10' and o['lab']=='random1' for k in LEARN]
    if st=='MC': return [(mc_cell,'MC',o,n,k,s) for s in range(3) for o in K for n in('none','sym20','sym40','pair20') for k in('lr','rf','lgb')]+[(mc_cell,'MC',dict(name=f'{a}_{b}',src=a,lab=b),'human',k,s) for s in range(3) for a,b in(('c10','aggre'),('c10','random1'),('c10','worse'),('c100','coarse')) for k in('lr','rf','lgb')]
    if st=='COST': return [(cost_cell,'FRESH',o,'sym20',k,0) for o in [q for q in fresh() if q['name'] in('F574','F42571','npz_supercon')] for k in LEARN]
def path2(st,j): return f'{OUT}{st}/'+'_'.join(map(str,[j[1],nm(j[2]),*j[3:6],*[a for a in j[6:] if isinstance(a,int)]]))+'.csv'
def run2(st,j):
    warnings.filterwarnings('ignore'); q=path2(st,j)
    if os.path.exists(q): return 0
    try: t=time.time(); d=pd.DataFrame(j[0](*j[1:])); d['cell_sec']=round(time.time()-t,1); d.to_csv(q+'.tmp',index=False); os.replace(q+'.tmp',q); return 0
    except Exception: open(q[:-4]+'.err','w').write(traceback.format_exc()); return 1
if __name__=='__main__':
    import ext; J=[]
    for st in sys.argv[1].split(','): os.makedirs(OUT+st,exist_ok=True); J+=[(st,j) for j in ext.jobs2(st)]
    if len(sys.argv)>3: J=J[::max(1,len(J)//int(sys.argv[3]))][:int(sys.argv[3])]         # a small sample, for testing
    J=[(s,j) for s,j in J if not os.path.exists(path2(s,j))]; t=time.time(); e=0; print(sys.argv[1],len(J),'to do',flush=True)
    for i,x in enumerate(Parallel(int(sys.argv[2]),batch_size=1,return_as='generator_unordered')(delayed(ext.run2)(s,j) for s,j in J),1):
        e+=x
        if i%50==0 or i==len(J): print(f'{i}/{len(J)} done, {e} errors, {(time.time()-t)/60:.1f} min',flush=True)
