"""Confirmatory study. usage: study.py STAGE jobs      STAGE = DEVCHECK | FRESH | REAL | TEST | SWEEP
One CSV per cell in results/study/STAGE, written atomically, so a stopped run resumes where it left off."""
import sys,os,json,time,hashlib,traceback; sys.path.insert(0,'pilot'); sys.path.insert(0,'study')
from feaslib import *; import gate
NOISE=('none','sym10','sym20','sym40','asym','bnd'); LEARN=('lr','rf','lgb','xgb','cat'); OUT='results/study/'
def fresh():
    L=json.load(open('pilot/FRESH_proposed.json')); return sorted(L,key=lambda o:hashlib.sha256(('paper6fresh:'+o['name']).encode()).hexdigest())
def load_fresh(o,seed,ntr=6000,nte=4000):
    z=np.load(o['path'],allow_pickle=True); X=np.nan_to_num(z['X'].astype(np.float32),nan=-999.,posinf=1e9,neginf=-1e9); y=z['y']
    if o['rule']=='above median': y=y.astype(float); b=y>np.median(y)
    else: u,c=np.unique(y,return_counts=True); b=y==u[c.argmax()]
    y=(b if b.mean()<=.5 else ~b).astype(int); p=np.random.RandomState(seed).permutation(len(y)); m=min(ntr,int(.6*len(y))); p=p[:m+nte]
    return X[p[:m]],y[p[:m]],X[p[m:]],y[p[m:]],None
def load_real(t,seed,ntr=6000,nte=4000):
    """True label y, given label yn. Text and image reductions are fitted on training rows only, without labels."""
    from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.decomposition import TruncatedSVD,PCA; from real_tasks import alle,cifar_labels
    q=f"data_real/tasks/{t['name']}_{seed}_{ntr}.npz"
    if not os.path.exists(q):
        if t['src']=='allenoise': x,c,n=alle()
        else: c,n=cifar_labels(); x=np.load('data_real/cifar10/features.npz')['X']
        s=np.where(((c==t['a'])|(c==t['b']))&((n==t['a'])|(n==t['b'])))[0]; assert len(s)==t['rows']
        y,yn=(c[s]==t['b']).astype(int),(n[s]==t['b']).astype(int)
        if y.mean()>.5: y,yn=1-y,1-yn
        p=np.random.RandomState(seed).permutation(len(s)); m=min(ntr,int(.6*len(s))); p=p[:m+nte]; a,b=s[p[:m]],s[p[m:]]
        if t['src']=='allenoise': v=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True).fit(x[a]); r=TruncatedSVD(50,random_state=0).fit(v.transform(x[a])); A,B=r.transform(v.transform(x[a])),r.transform(v.transform(x[b]))
        else: r=PCA(50,random_state=0).fit(x[a]); A,B=r.transform(x[a]),r.transform(x[b])
        tmp=q+f'.{os.getpid()}.npz'; np.savez(tmp,A=A.astype(np.float32),ya=y[p[:m]],B=B.astype(np.float32),yb=y[p[m:]],yn=yn[p[:m]]); os.replace(tmp,q)
    z=np.load(q); return z['A'],z['ya'],z['B'],z['yb'],z['yn']
def get(pool,o,seed,*k):
    if pool=='REAL': return load_real(o,seed,*k)
    if pool in('FRESH','SWEEP'): return load_fresh(o,seed,*k)
    return (*load(o,seed,*k),None)
nm=lambda o:o['name'] if isinstance(o,dict) else os.path.basename(o)[:-4]
def subgroup(X,y,r):                 # sweep only: 40% flips inside one subgroup (top quarter of the column with most distinct values), none elsewhere
    j=max(range(X.shape[1]),key=lambda i:len(np.unique(X[:,i]))); f=(X[:,j]>=np.quantile(X[:,j],.75))&(r.rand(len(y))<.4); return np.where(f,1-y,y),f
def cell(pool,o,nk,kind,seed,M=200,wrong=0.,only=None,cap=(6000,4000)):
    t0=time.time(); X,y,Xt,yt,given=get(pool,o,seed,*cap); r=np.random.RandomState(1000+seed); n=len(y); M=min(M,n//2)
    if given is not None: yn=given; fl=yn!=y
    elif nk=='sub': yn,fl=subgroup(X,y,r)
    else: yn,fl=noise(y,oof('lgb',X,y,folds(y,5,seed)) if nk=='bnd' else None,nk,r)
    ya=y                             # answers given by the audit
    if wrong: f=np.random.RandomState(90+seed).rand(n)<wrong; ya=np.where(f,1-y,y)
    mu,sd=X.mean(0),X.std(0)+1e-9; Z=np.clip((X-mu)/sd,-10,10)
    if kind=='lr': X,Xt=Z,np.clip((Xt-mu)/sd,-10,10)
    F=folds(yn,5,seed); out=[]; w=lambda m:only is None or m in only
    def add(m,q,k=None):
        d=dict(pool=pool,set=nm(o),noise=nk,model=kind,seed=seed,M=M,wrong=wrong,m=m,**score(q,yt),removed=np.nan,false_rm=np.nan,n=n,noise_rate=fl.mean())
        if k is not None: d.update(removed=(~k).mean(),false_rm=((~k)&~fl).mean())
        out.append(d)
    def flt(m,k,lab=yn): g=F1(kind,X[k],lab[k])(Xt); add(m,g,k); return g
    p=OOF(kind,X,yn,F); raw=F1(kind,X,yn)(Xt); add('raw',raw); po=np.where(yn==1,p,1-p); k=f_cl(p,yn); cl=flt('cl',k); ocl=OOF(kind,X,yn,F,k)
    if w('clean'): add('clean',F1(kind,X,y)(Xt))
    if w('random'): flt('random',np.random.RandomState(7+seed).permutation(k))
    if w('relabel'): add('relabel',F1(kind,X,np.where(k,yn,1-yn))(Xt))
    if w('half'): flt('half',po>=.5)
    if w('margin'): z=np.ones(n,bool); z[np.argsort(po,kind='stable')[:(~k).sum()]]=False; flt('margin',z)     # same number of rows as confident learning, lowest margin first
    if w('enn'): I=NearestNeighbors(n_neighbors=6,n_jobs=1).fit(Z).kneighbors(Z,return_distance=False)[:,1:]; flt('enn',(yn[I]==yn[:,None]).mean(1)>=.5)
    if w('cl+iso'): add('cl+iso',iso(ocl,yn)(cl))
    if w('lwcal'): add('lwcal',lwcal(p,yn)(raw))
    r=np.random.RandomState(50+seed); A=r.choice(n,M,replace=False); T=np.zeros(n,bool); T[A]=1; y2=np.where(T,ya,yn)
    def tuned(m,sc):
        sc=np.where(T,np.inf,sc); best=(9,0)
        for q in(0,.05,.1,.2,.3,.4): kk=sc>=np.sort(sc)[int(q*n)]; h=OOF(kind,X,y2,F,kk); best=min(best,(nll(h[A],ya[A]),q))
        flt(m,sc>=np.sort(sc)[int(best[1]*n)],y2)
    if w('tuned'): tuned('tuned',po)
    if w('caltuned'): c=iso(p[A],ya[A]) if len(np.unique(ya[A]))>1 else (lambda z:z); pc=np.clip(c(p),0,1); tuned('caltuned',np.where(yn==1,pc,1-pc)+1e-6*po)
    for m,t,q in(('raw+platt',raw[:,None],p[:,None]),('cl+platt',cl[:,None],ocl[:,None]),('stack',np.c_[raw,cl],np.c_[p,ocl])):
        if w(m): g=platt(lg(q[A]),ya[A]); add(m,g(lg(t)) if g else raw if m=='stack' else t[:,0])
    a=((yn[A]==1)&(ya[A]==0)).sum()/max(1,(ya[A]==0).sum()); b=((yn[A]==0)&(ya[A]==1)).sum()/max(1,(ya[A]==1).sum())
    if w('rates'): add('rates',np.clip((iso(p,yn)(raw)-a)/max(1-a-b,.1),0,1))
    if w('irbl'): gT=F1(kind if kind!='lgb' else 'rf',X[A],ya[A])(X); v=np.clip(np.where(yn==1,gT,1-gT)/clip(po),0,10); v[T]=1; add('irbl',F1(kind,X,y2,v)(Xt))
    # the repair
    I1,I0=np.where(~k)[0],np.where(k)[0]; m1=min(M//2,len(I1)); B=np.r_[r.choice(I1,m1,replace=False),r.choice(I0,M-m1,replace=False)]
    W=np.r_[np.full(m1,len(I1)/max(m1,1)),np.full(M-m1,len(I0)/(M-m1))]; W=W/W.mean()
    def rounds(B,W,R):
        h=p
        for i in range(R): u=errp(np.where(yn==1,h,1-h),yn,B,W,ya); s=np.where(yn==1,1-u,u); h=gate.SO(kind,X,s,F); yield s,h
    def avg(m,s,h): t=gate.S1(kind,X,s)(Xt); add(m,betaS(SG((lg(h)+lg(p))/2),s)(SG((lg(t)+lg(raw))/2))); return t
    (s1,h1),(s,h)=rounds(B,W,2); t=avg('prop',s,h)
    if w('no_avg'): add('no_avg',betaS(h,s)(t))
    if w('no_refit'): add('no_refit',betaS(p,s)(raw))
    if w('no_map'): add('no_map',SG((lg(t)+lg(raw))/2))
    if w('one_round'): avg('one_round',s1,h1)
    if w('srs'): _,(s2,h2)=rounds(A,np.ones(M),2); avg('srs',s2,h2)
    for d in out: d['sec']=round(time.time()-t0,1)
    return out
def jobs(stage):
    S=json.load(open('pilot/SPLIT.json')); K=('raw','cl','raw+platt','tuned','stack','prop')
    if stage=='DEVCHECK': return [('DEV',f,n,k,0) for f in S['DEV'] for n in('none','sym20') for k in LEARN]
    if stage=='FRESH': return [('FRESH',o,n,k,s) for s in range(5) for o in fresh() for n in NOISE for k in LEARN]
    if stage=='REAL': return [('REAL',o,'human',k,s) for s in range(5) for o in json.load(open('study/REAL.json')) for k in LEARN]
    if stage=='TEST': return [('TEST',f,n,k,s) for s in range(10,15) for f in S['TEST'] for n in NOISE for k in LEARN]
    if stage=='SWEEP':
        D=[(o,k,s) for s in range(3) for o in fresh()[:12] for k in('rf','lgb')]
        return [('SWEEP',o,'sym20',k,s,M,0.,K) for o,k,s in D for M in(50,100,200,400,800)]+[('SWEEP',o,'sym20',k,s,200,e,K) for o,k,s in D for e in(.05,.1)]+[('SWEEP',o,'sub',k,s,200,0.,K) for o,k,s in D]
def path(stage,j): return f"{OUT}{stage}/"+'_'.join(map(str,[nm(j[1]),*j[2:5],*j[5:7]]))+'.csv'
def run(stage,j):
    warnings.filterwarnings('ignore'); q=path(stage,j)
    if os.path.exists(q): return 0
    try: d=pd.DataFrame(cell(*j)); d.to_csv(q+'.tmp',index=False); os.replace(q+'.tmp',q); return 0
    except Exception: open(q[:-4]+'.err','w').write(traceback.format_exc()); return 1
if __name__=='__main__':
    stage=sys.argv[1]; os.makedirs(OUT+stage,exist_ok=True); J=jobs(stage); t=time.time(); todo=[j for j in J if not os.path.exists(path(stage,j))]
    if len(sys.argv)>3: todo=todo[int(sys.argv[3])::int(sys.argv[4])]
    print(stage,len(J),'cells,',len(todo),'to do',flush=True)
    import study                     # workers import the module by name
    e=0
    for i,x in enumerate(Parallel(int(sys.argv[2]),batch_size=1,return_as='generator_unordered')(delayed(study.run)(stage,j) for j in todo),1):
        e+=x
        if i%100==0 or i==len(todo): print(f'{i}/{len(todo)} done, {e} errors, {(time.time()-t)/60:.1f} min',flush=True)
