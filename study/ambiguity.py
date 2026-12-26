"""Bayes-error estimate per set, once, from a calibrated model fitted on true labels (same recipe as the DEV estimate behind the 0.10 cut: LightGBM, out of fold, beta map, seed 0, up to 2,500 training rows).
usage: ambiguity.py POOL"""
import sys; sys.path[:0]=['pilot','study']; from study import *
def amb(pool,o):
    X,y=get(pool,o,0,2500,3000)[:2]; p=oof('lgb',X,y,folds(y,5,0)); p=beta(p,y)(p); return dict(set=nm(o),m=np.minimum(p,1-p).mean())
if __name__=='__main__':
    pool=sys.argv[1]; L=fresh() if pool=='FRESH' else json.load(open('study/REAL.json')) if pool=='REAL' else json.load(open('pilot/SPLIT.json'))[pool]
    d=pd.DataFrame([amb(pool,o) for o in L]); d.to_csv(f'results/study/ambiguity_{pool}.csv',index=False); print(pool,len(d),'sets')
    if pool=='DEV': e=pd.read_csv('results/ambiguity_DEV.csv').set_index('set').m; print('max gap to pilot estimate',abs(d.set_index('set').m-e).max())
