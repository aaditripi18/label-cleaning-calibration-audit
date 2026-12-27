"""Alternative Bayes-error estimates (study/ext2/PLAN.md, part 1). usage: bayes_check.py JOBS"""
import sys,os; sys.path[:0]=['pilot','study','study/ext']; import ext; from ext import *
from joblib import Parallel,delayed; from sklearn.ensemble import RandomForestClassifier; from sklearn.neighbors import KNeighborsClassifier; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import LogisticRegression
def est(pool,o):
    warnings.filterwarnings('ignore'); X,y=(load_nat(o,0,2500,3000) if pool=='NATB' else get2(pool,o,0,2500,3000))[:2]; F=folds(y,5,0); m=lambda p:float(np.minimum(p,1-p).mean()); c=lambda p:m(beta(p,y)(p))
    def cv(mk):
        p=np.zeros(len(y))
        for a,b in F: p[b]=mk().fit(X[a],y[a]).predict_proba(X[b])[:,1]
        return p
    g=oof('lgb',X,y,F); r=RandomForestClassifier(300,min_samples_leaf=3,oob_score=True,n_jobs=1,random_state=0).fit(X,y).oob_decision_function_[:,1]
    return dict(pool=pool,set=nm(o),n=len(y),locked=c(g),rf=c(r),knn=c(cv(lambda:make_pipeline(StandardScaler(),KNeighborsClassifier(25)))),lr=c(cv(lambda:make_pipeline(StandardScaler(),LogisticRegression(max_iter=300)))),err=float(((g>=.5)!=y).mean()))
if __name__=='__main__':
    L=[('FRESH',o) for o in fresh()]+[('TEST',o) for o in json.load(open('pilot/SPLIT.json'))['TEST']]+[('NATB',o) for o in X0['binary']]+[('REAL',o) for o in json.load(open('study/REAL.json'))]
    d=pd.DataFrame(Parallel(int(sys.argv[1]))(delayed(est)(*a) for a in L)); d.to_csv('results/ext2/bayes_error.csv',index=False)
    for p in('FRESH','TEST','REAL'): e=pd.read_csv(f'results/study/ambiguity_{p}.csv').set_index('set').m; q=d[d.pool==p].set_index('set').locked; print(p,len(q),'max gap to the locked estimate',abs(q-e.reindex(q.index)).max())
