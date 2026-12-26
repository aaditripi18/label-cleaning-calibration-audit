import json,pandas as pd,numpy as np
from scipy.stats import wilcoxon
D=pd.read_pickle('logs/FRESH.pkl');E=pd.read_pickle('logs/REAL.pkl')
A=pd.read_csv('results/study/ambiguity_FRESH.csv').set_index('set').m
P=lambda d,v='ll':d.pivot_table(index='set',columns='m',values=v)
for nm,d in [('FRESH',D),('FRESH none',D[D.noise=='none']),('FRESH noisy',D[D.noise!='none']),('FRESH overlap',D[D.set.isin(A[A>=.1].index)]),('alle',E[E.set.str.startswith('alle')]),('cifar',E[E.set.str.startswith('cifar')])]:
    for v in ['ll','brier','ece','cost']:
        u=P(d,v);print(nm,v,'cl worse',(u.cl>u.raw).sum(),'/',len(u),'med',round(100*(u.cl/u.raw-1).median(),1),'| prop better than raw',(u.prop<u.raw).sum(),'cl',(u.prop<u.cl).sum(),'tuned',(u.prop<u.tuned).sum(),'stack',(u.prop<u['stack']).sum())
rep=['npz_supercon','npz_wine','G43752','G43963'];s=[x for x in A.index if not any(x.startswith(r) or r in x for r in rep)];print('kept',len(s))
u=P(D[D.set.isin(s)]);z=P(D[D.set.isin(s)&(D.noise=='none')]);h=u[A.reindex(u.index)>=.1]
print('no-repeat: H1a',(z.cl>z.raw).sum(),len(z),'H1b',(h.cl>h.raw).sum(),len(h),'prop beats',{b:int((u.prop<u[b]).sum()) for b in ['raw','cl','tuned','caltuned','stack','raw+platt','cl+platt','lwcal','rates','irbl']})
J=json.load(open('pilot/FRESH_proposed.json'));print(type(J),str(J)[:900])
u=P(D);x=pd.DataFrame({'amb':A,'cl%':100*(u.cl/u.raw-1),'prop_vs_stack%':100*(1-u.prop/u['stack'])}).sort_values('amb');print(x.round(3).to_string())
u=P(D);f=D[D.m.isin(['cl'])];print('filters worse than raw /36:',{b:(int((u[b]>u.raw).sum()),round(100*(u[b]/u.raw-1).median(),1)) for b in ['cl','margin','enn','half','random','relabel','tuned','caltuned']})
