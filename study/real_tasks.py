"""Count-only list of tasks with real human label errors. Uses row counts and error rates; no model is fitted.
Rule: both labels of a row must lie in the pair; at least 1,000 rows; at least 10% correctly labelled rows in the smaller class; at least 3% wrong labels;
pairs taken from the highest error rate down, each category or class used at most once. AlleNoise: categories cut at the fourth level. CIFAR-10N: 'worse_label'."""
import pandas as pd,numpy as np,torch,itertools,json
from torch.serialization import safe_globals; import numpy._core.multiarray as M
def cifar_labels():
    with safe_globals([(M._reconstruct,'numpy.core.multiarray._reconstruct'),np.ndarray,np.dtype]+[type(np.dtype(t)) for t in('int64','int32','uint8')]): z=torch.load('data_real/cifar10n/CIFAR-10_human.pt',weights_only=True)
    return np.array(z['clean_label']),np.array(z['worse_label'])
def alle():
    d=pd.read_csv('data_real/allenoise/full_dataset.csv',sep='\t',quoting=3); m=pd.read_csv('data_real/allenoise/category_mapping.csv',sep='\t'); P={k:' > '.join(v.split(' > ')[:4]) for k,v in zip(m.category_label,m.category_name)}
    return d.text.values,d.clean_category_id.map(P).values,d.noisy_category_id.map(P).values
def pairs(c,n):
    t=pd.DataFrame(dict(a=c,b=n)); x=t[t.a!=t.b]; k=pd.Series([tuple(sorted(p)) for p in zip(x.a,x.b)]).value_counts(); ok=t.a[t.a==t.b].value_counts(); q=[]
    for (u,v),e in k.items():
        nu,nv=ok.get(u,0),ok.get(v,0); s=nu+nv+e
        if s>=1000 and min(nu,nv)/s>=.1 and e/s>=.03: q.append((-e/s,u,v,int(s)))
    used=set(); out=[]
    for e,u,v,s in sorted(q):
        if u in used or v in used: continue
        used|={u,v}; out.append((u,v,s,round(-float(e),4)))
    return out
if __name__=='__main__':
    _,c,n=alle(); L=[dict(name=f'alle{i:02d}',src='allenoise',a=u,b=v,rows=s,wrong=e) for i,(u,v,s,e) in enumerate(pairs(c,n))]
    c,n=cifar_labels(); L+=[dict(name=f'cifar{i}',src='cifar10n',a=int(u),b=int(v),rows=s,wrong=e) for i,(u,v,s,e) in enumerate(pairs(c,n))]
    json.dump(L,open('study/REAL.json','w'),indent=1); [print(x) for x in L]; print(len(L))
