"""Loader checks without fitting any classifier: shapes, class shares, label agreement, no shared rows between training and test."""
import sys; sys.path[:0]=['pilot','study']; from study import *
from collections import Counter
for pool,L in(('FRESH',fresh()),('REAL',[t for t in json.load(open('study/REAL.json')) if t['src']=='allenoise' or os.path.exists('data_real/cifar10/features.npz')])):
    for o in L:
        X,y,Xt,yt,g=get(pool,o,0); assert np.isfinite(X).all() and np.isfinite(Xt).all() and len(X)==len(y) and len(Xt)==len(yt)>=400 and set(np.unique(y))==set(np.unique(yt))=={0,1}
        a=Counter(x.tobytes() for x in X); dup=np.mean([x.tobytes() in a for x in Xt]); print(pool,nm(o),X.shape,len(yt),'positives %.2f'%y.mean(),'' if g is None else 'wrong labels %.3f'%(g!=y).mean(),'test rows with an identical training row %.3f'%dup)
print('jobs',{s:len(jobs(s)) for s in('FRESH','REAL','TEST','SWEEP')},'unique files',{s:len({path(s,j) for j in jobs(s)}) for s in('FRESH','REAL','TEST','SWEEP')})
