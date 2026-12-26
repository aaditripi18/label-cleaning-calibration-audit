import sys,numpy as np,pandas as pd; from scipy.stats import wilcoxon,spearmanr
d=pd.read_csv(sys.argv[1]); N=d.set.nunique(); print('sets',N,'rows',len(d))
def piv(e,v): return e.pivot_table(index='set',columns='m',values=v)
def cmp(P,a,b):    # a lower than b
    x=P[b]-P[a]; return f'{(x>0).sum()}/{len(x)} p={wilcoxon(x,alternative="greater").pvalue:.2e} median rel {100*np.median(x/P[b]):.1f}%'
z=d[d.noise=='none']; Z=piv(z,'ll'); print('no added noise: raw lower ll than cl',cmp(Z,'raw','cl')); print('random lower than cl',cmp(Z,'random','cl')); print('median rel rise',(Z.cl/Z.raw-1).median().round(3)); 
A=piv(z,'acc'); print('acc change cl-raw median',(100*(A.cl-A.raw)).median().round(2)); print('false flags at none, median',z.groupby('set').removed.mean().median().round(3))
for k,e in z.groupby('model'): q=piv(e,'ll'); print(' ',k,cmp(q,'raw','cl'),'|',cmp(q,'random','cl'))
q=z.pivot_table(index=['set','model'],columns='m',values='ece'); r=z.groupby(['set','model']).removed.mean(); s=spearmanr(r,q.cl-q.raw); print('deleted correct mass vs ECE rise rho',round(s[0],3),s[1])
for k in('rf','lgb','lr'):
    if k in set(d.model): print('  rho',k,np.round(spearmanr(r.xs(k,level='model'),(q.cl-q.raw).xs(k,level='model')),4))
for v in('ll','brier','cost','ece'):
    P=piv(d,v); print('==',v,P.mean().sort_values().round(4).to_dict())
    for b in('raw','cl','cl+iso','corr_only','raw_map','raw+platt','cl+platt','cl+platt_str','stack','rates','irbl'): print('  prop <',b,cmp(P,'prop',b))
for k,e in d.groupby('model'): P=piv(e,'ll'); print(k,{b:cmp(P,'prop',b) for b in('raw+platt','cl+platt','stack')})
for k,e in d.groupby('noise'): P=piv(e,'ll'); print(k,{b:cmp(P,'prop',b) for b in('raw','raw+platt','cl+platt','stack')})
print('harm at none: prop/raw',(Z.prop/Z.raw-1).describe().round(3).to_dict(),'within 2%:',((Z.prop/Z.raw)<=1.02).mean())
