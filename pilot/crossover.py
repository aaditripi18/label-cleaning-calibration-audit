"""DEV-only check of the crossover rule: under symmetric noise rate r, a deterministic filter makes the probability error at x larger iff m(x) > r/(1+2r), m = min(p, 1-p)."""
import sys,json,os; sys.path.insert(0,'pilot'); from core import *; import pandas as pd
from joblib import Parallel,delayed; from scipy.stats import spearmanr
# (a) exact numbers: known probability, Bayes-rule filter, noisy labels
r=np.random.RandomState(0); n=400000
for a in(.5,2,8):
    e=r.beta(a,a,n)
    for rho in(.05,.1,.2,.4):
        m=np.minimum(e,1-e); y=r.rand(n)<e; f=r.rand(n)<rho; yo=y^f; keep=yo==(e>=.5); b=(e*50).astype(int)
        d=np.array([abs(yo[keep&(b==k)].mean()-e[b==k].mean())*(b==k).mean() for k in range(50) if (keep&(b==k)).any()]).sum(); w=np.array([abs(yo[b==k].mean()-e[b==k].mean())*(b==k).mean() for k in range(50) if (b==k).any()]).sum()
        print('beta',a,'noise',rho,'error after deletion %.4f (theory %.4f) | without %.4f (theory %.4f) | harm share %.2f'%(d,m.mean(),w,(rho*(1-2*m)).mean(),(m>rho/(1+2*rho)).mean()))
# (b) mean ambiguity per DEV set from a calibrated clean-label model
def amb(f):
    X,y,_,_=load(f,0,2500,3000); p=oof('lgb',X,y,folds(y,5,0)); p=beta(p,y)(p); m=np.minimum(p,1-p); return dict(set=os.path.basename(f)[:-4],m=m.mean())
if __name__=='__main__': pd.DataFrame(Parallel(4)(delayed(amb)(f) for f in json.load(open('pilot/SPLIT.json'))['DEV'])).to_csv('results/ambiguity_DEV.csv',index=False)
