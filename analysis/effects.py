"""Paired effect sizes over datasets: wins, median gain with a bootstrap interval, Hodges-Lehmann estimate, matched-pairs rank-biserial correlation, one-sided Wilcoxon p."""
import numpy as np
from scipy.stats import wilcoxon,rankdata
IDX={}
def boot(x,B=10000):
    x=np.asarray(x,float);n=len(x)
    if n not in IDX:IDX[n]=np.random.RandomState(0).randint(0,n,(B,n))
    return np.percentile(np.median(x[IDX[n]],1),[2.5,97.5])
def eff(a,b):
    """a: method, b: rival, one value per dataset, lower is better. Gains in % of the rival."""
    a,b=np.asarray(a,float),np.asarray(b,float);g=100*(1-a/b);l=np.log(a/b);n=len(l);i,j=np.triu_indices(n);h=100*(1-np.exp(np.median((l[i]+l[j])/2)));d=b-a;k=d!=0;r=rankdata(abs(d[k]));s=np.sign(d[k])
    return dict(n=n,wins=int((d>0).sum()),gain=np.median(g),lo=boot(g)[0],hi=boot(g)[1],hl=h,rb=float((r*s).sum()/r.sum()) if k.any() else 0.,p=float(wilcoxon(d,alternative='greater').pvalue) if k.any() else 1.)
