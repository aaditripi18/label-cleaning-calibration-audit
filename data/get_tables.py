"""Download the 90 source tables and build the files the locked study code reads.

    python data/get_tables.py                 download, build, check
    python data/get_tables.py --build-only    use source files that are already in the folder

The dataset lists were locked with absolute paths, so the tables are written to the folder named there
(C:/Projects/q1-paper5-phase1/data_raw). On Linux and macOS that name is a relative path, and the folder is made inside
the repository. Run from the repository root. Sources and terms of use: data/sources.json."""
import csv,hashlib,io,json,os,re,sys,time,urllib.request,zipfile,numpy as np,pandas as pd
R='C:/Projects/q1-paper5-phase1/data_raw'
if '--root' in sys.argv: R=sys.argv[sys.argv.index('--root')+1]
S=json.load(open('data/sources.json',encoding='utf8'))
def fetch(url,f):
    if os.path.exists(f) and os.path.getsize(f): return
    os.makedirs(os.path.dirname(f),exist_ok=True)
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'dataset-download'}),timeout=300) as r,open(f+'.part','wb') as o:
                while b:=r.read(1<<20): o.write(b)
            os.replace(f+'.part',f); return
        except Exception as e:
            if k==3: raise
            print('retry',url,e,flush=True); time.sleep(5*(k+1))
# ---- UCI and ASlib tables. X keeps the row order of the source file; text columns become sorted integer codes
def Z(i): return zipfile.ZipFile(f'{R}/uci/{i}.zip')
def enc(a): return pd.factorize(np.asarray(a).astype(str),sort=True)[0]
def num(d): return np.column_stack([d[c].values.astype(float) if pd.api.types.is_numeric_dtype(d[c]) else enc(d[c]).astype(float) for c in d.columns])
def text(i,f,**k): return pd.read_csv(Z(i).open(f),**k)
def xls(i,f,**k): return pd.read_excel(io.BytesIO(Z(i).read(f)),**k)
def arff(t): return pd.DataFrame([l.split(',') for l in re.split('@data',t,flags=re.I)[1].splitlines() if l.strip()])
def last(d,cls=True): return d.iloc[:,:-1].values.astype(float),enc(d.iloc[:,-1]) if cls else d.iloc[:,-1].values.astype(float)
def concrete(): d=xls(165,'Concrete_Data.xls').values.astype(float); return d[:,:8],d[:,8]
def airfoil(): d=np.loadtxt(Z(291).open('airfoil_self_noise.dat')); return d[:,:5],d[:,5]
def supercon(): return last(text(464,'train.csv'),False)
def magic(): return last(text(159,'magic04.data',header=None))
def htru2(): d=text(372,'HTRU_2.csv',header=None); return d.iloc[:,:8].values.astype(float),d[8].values.astype(int)
def adult(): d=text(2,'adult.data',header=None,skipinitialspace=True); return num(d.iloc[:,:-1]),enc(d.iloc[:,-1])
def credit(): d=xls(350,'default of credit card clients.xls',header=1); return d.iloc[:,1:-1].values.astype(float),d.iloc[:,-1].values.astype(int)
def shoppers(): d=text(468,'online_shoppers_intention.csv'); return num(d.iloc[:,:-1]),d.iloc[:,-1].astype(int).values
def banknote(): d=text(267,'data_banknote_authentication.txt',header=None); return d.iloc[:,:4].values,d[4].values
def abalone(): d=text(1,'abalone.data',header=None); return num(d.iloc[:,:-1]),d.iloc[:,-1].values.astype(float)
def drybean(): return last(xls(602,'DryBeanDataset/Dry_Bean_Dataset.xlsx'))
def qsar(): return last(text(254,'biodeg.csv',header=None,sep=';'))
def phishing(): d=np.array([l.split(',') for l in Z(327).read('Training Dataset.arff').decode().split('@data')[1].split('\n') if l.strip()],int); return d[:,:-1].astype(float),(d[:,-1]>0).astype(int)
def spambase(): d=text(94,'spambase.data',header=None); return d.iloc[:,:-1].values.astype(float),d.iloc[:,-1].values.astype(int)
def ctg(): d=xls(193,'CTG.xls',sheet_name='Raw Data').dropna(subset=['FileName','NSP']); return d.loc[:,'LB':'Tendency'].values.astype(float),d.NSP.astype(int).values
def crime(): d=text(183,'communities.data',header=None,na_values='?'); X=d.iloc[:,5:-1].astype(float); X=X.loc[:,X.isna().mean()<.5]; return X.fillna(X.median()).values,d.iloc[:,-1].values.astype(float)
def seoulbike(): z=Z(560); d=pd.read_csv(z.open(z.namelist()[0]),encoding='latin1'); return num(d.drop(columns=['Date',d.columns[1]])),np.sqrt(d.iloc[:,1].values.astype(float))
def rice(): return last(arff(Z(545).read('Rice_Cammeo_Osmancik.arff').decode()))
def grid(): d=text(471,'Data_for_UCI_named.csv'); return d.iloc[:,:12].values,enc(d.stabf)
def ccpp(): return last(xls(294,'CCPP/Folds5x2_pp.xlsx'),False)
def wine(): return last(pd.concat([text(186,f'winequality-{c}.csv',sep=';') for c in('red','white')]),False)
def dropout(): d=text(697,'data.csv',sep=';'); return num(d.iloc[:,:-1]),enc(d.iloc[:,-1])
def german(): d=text(144,'german.data',sep=' ',header=None); return num(d.iloc[:,:-1]),d.iloc[:,-1].values-1
def bankruptcy(): d=text(572,'data.csv'); return d.iloc[:,1:].values.astype(float),d.iloc[:,0].values
def asp():                                       # which solver is fastest on each instance
    def rd(f):
        L=open(f'{R}/x/ASP-POTASSCO/{f}.arff').read().split('\n'); a=[l.split()[1].strip("'") for l in L if l.upper().startswith('@ATTRIBUTE')]; i=[k for k,l in enumerate(L) if l.upper().startswith('@DATA')][0]
        return pd.DataFrame([l.split(',') for l in L[i+1:] if l.strip()],columns=a)
    F=rd('feature_values').drop(columns='repetition').set_index('instance_id').apply(pd.to_numeric,errors='coerce'); F=F.fillna(F.median()).fillna(0); A=rd('algorithm_runs')
    T=A.assign(r=A.runtime.astype(float)).pivot_table(index='instance_id',columns='algorithm',values='r'); T=T.reindex([i for i in F.index if i in T.index]); T=T[T.min(axis=1)<T.max(axis=1)]; return F.loc[T.index].values,enc(T.idxmin(axis=1))
FIRST='concrete airfoil supercon magic htru2 adult credit shoppers banknote abalone drybean qsar phishing spambase'.split()   # constant columns are dropped in these only
def table(n):
    X,y=globals()[n](); X=np.nan_to_num(np.asarray(X,float),nan=0,posinf=0,neginf=0); y=np.asarray(y); y=y.astype(float) if y.dtype.kind=='f' else y.astype(int)
    return (X[:,X.std(0)>0] if n in FIRST else X),y
# ---- OpenML tables: at most 43,000 rows in a fixed random order, medians for missing values
norm=lambda s:re.sub(r'[^a-z0-9]','',s.lower())
def openml(k):
    o=S['openml'][k]; L=open(f"{R}/{o['folder']}/{k[1:]}.arff",encoding='utf8',errors='replace').read().splitlines(); names=[];nom=[]
    for i,l in enumerate(L):
        q=l.strip()
        if q.lower().startswith('@attribute'):
            m=re.match(r"@attribute\s+('(?:[^'\\]|\\.)*'|\"[^\"]*\"|\S+)\s+(.*)",q,re.I); names.append(m[1].strip('\'"')); z=m[2].strip().lower(); nom.append(z[0]=='{' or z.startswith(('string','date') if k[0]=='G' else 'string'))
        elif q.lower().startswith('@data'): s=i+1; break
    D=[l for l in L[s:] if l.strip() and l[0]!='%']; D=[D[j] for j in np.random.default_rng(1).permutation(len(D))[:43000]]
    qc="'" if sum("'" in l for l in D[:200])>sum('"' in l for l in D[:200]) else '"'; W=[x for x in csv.reader(D,quotechar=qc,escapechar='\\',skipinitialspace=True) if len(x)==len(names)]
    t=[j for j,n in enumerate(names) if norm(n)==norm(o['target'])][0]; dr={norm(a) for a in o['drop']}; keep=[j for j,n in enumerate(names) if j!=t and norm(n) not in dr]
    def col(j):
        v=[x[j].strip() for x in W]
        if nom[j]: u={a:b for b,a in enumerate(sorted(set(v)-{'?'}))}; return np.array([u.get(a,np.nan) for a in v],float)
        return np.array([np.nan if a in('?','') else float(a) for a in v])
    X=np.c_[tuple(col(j) for j in keep)]; y=col(t); ok=~np.isnan(y); X,y=X[ok],y[ok]; X=np.where(np.isnan(X),np.nanmedian(X,0),X); X=X[:,X.std(0)>0]
    if (k[0]=='G' and nom[t]) or len(set(y))<=10: v,c=np.unique(y,return_counts=True); y=(y==v[c.argmax()]).astype(float)
    return X.astype('f4'),y
def digest(X,y): return hashlib.sha256(str(X.shape).encode()+np.ascontiguousarray(X,dtype='<f8').tobytes()+np.ascontiguousarray(y,dtype='<f8').tobytes()).hexdigest()
def build(k):
    if k.startswith('npz_'): X,y=table(k[4:]); f=f'{R}/{k}.npz'
    else: X,y=openml(k); f=f"{R}/{S['openml'][k]['folder']}/{k}.npz"
    return X,y,f
if __name__=='__main__':
    if '--build-only' not in sys.argv:
        for k,o in S['uci'].items(): fetch(o['url'],f"{R}/uci/{k}.zip")
        for f,u in S['aslib']['files'].items(): fetch(u,f'{R}/x/ASP-POTASSCO/{f}')
        for k,o in S['openml'].items(): fetch(o['url'],f"{R}/{o['folder']}/{k[1:]}.arff")
    H=dict(l.split()[::-1] for l in open('data/CONTENT_SHA256.txt') if l.strip()); bad=[]
    for k in H:
        try: X,y,f=build(k)
        except Exception as e: print(k,'FAILED',type(e).__name__,e,flush=True); bad.append(k); continue
        os.makedirs(os.path.dirname(f),exist_ok=True); np.savez(f,X=X,y=y); ok=digest(X,y)==H[k]; bad+=[] if ok else [k]; print(k,X.shape,'same as in the study' if ok else 'DIFFERS from the study',flush=True)
    print(len(H)-len(bad),'of',len(H),'tables match'); sys.exit(bool(bad))
