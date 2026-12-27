"""Extension sets: Bayes-error estimate (same recipe as study/ambiguity.py), repeated rows between and within the seed-0 training and test parts, conflicting labels, constant columns, missing values."""
import sys,os; sys.path[:0]=['pilot','study','study/ext']; import ext; from ext import *
warnings.filterwarnings('ignore')
def one(o,b):
    A,y,B,yt=load_nat(o,0)[:4]; k=lambda M:[r.tobytes() for r in np.ascontiguousarray(M)]; a,t=k(A),k(B); S=set(a); g={}
    for r,v in zip(a,y): g.setdefault(r,set()).add(int(v))
    d=dict(set=o['name'],title=o['title'],rows=o['rows'],n_train=len(y),n_test=len(yt),dup_test=np.mean([r in S for r in t]),dup_train=1-len(S)/len(a),conflict=np.mean([len(g[r])>1 for r in a]),const=int((A.std(0)==0).sum()),missing=float(np.isnan(np.load(o['path'],allow_pickle=True)['X'].astype('f4')).mean()),minority=np.bincount(y).min()/len(y))
    if b: X,yy=load_nat(o,0,2500,3000)[:2]; p=oof('lgb',X,yy,folds(yy,5,0)); p=beta(p,yy)(p); d['m']=np.minimum(p,1-p).mean()
    return d
if __name__=='__main__':
    os.makedirs('results/ext/summary',exist_ok=True); d=pd.DataFrame([one(o,1) for o in X0['binary']]+[one(o,0) for o in X0['multiclass']]); d.to_csv('results/ext/summary/hygiene.csv',index=False); print(d.round(3).to_string())
