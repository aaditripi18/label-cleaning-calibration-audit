import glob,pandas as pd,numpy as np,sys
from scipy.stats import wilcoxon,spearmanr
R='results/study/'
import os
def rd(s):
    c='logs/'+s+'.pkl'
    if not os.path.exists(c): pd.concat([pd.read_csv(f) for f in sorted(glob.glob(R+s+'/*.csv'))],ignore_index=True).to_pickle(c)
    return pd.read_pickle(c)
D=rd('FRESH');E=rd('REAL')
A=pd.read_csv(R+'ambiguity_FRESH.csv').set_index('set').m;AR=pd.read_csv(R+'ambiguity_REAL.csv').set_index('set').m
P=lambda d,v='ll':d.pivot_table(index='set',columns='m',values=v)
pc=lambda t,a,b:100*(t[a]/t[b]-1)
t=P(D);x=pc(t,'cl','raw');print('overall harm',(x>0).sum(),x.median())
q=pd.DataFrame({'amb':A,'d':x}).sort_values('amb')
for lo,hi in [(0,.05),(.05,.1),(.1,.15),(.15,.2),(.2,.3),(.3,.6)]:
    k=q[(q.amb>=lo)&(q.amb<hi)];print(lo,hi,len(k),'worse',(k.d>0).sum(),'med',round(k.d.median(),1))
print('\nby group: cl worse/36, med%, acc change, prop beats stack, gain med')
for c in ['model','noise']:
    for g,d in D.groupby(c):
        u=P(d);a=P(d,'acc');y=pc(u,'cl','raw')
        h=y[A.reindex(y.index)>=.1]
        print(c,g,(y>0).sum(),round(y.median(),1),'| overlap',(h>0).sum(),len(h),'| acc',round(100*(a.cl-a.raw).median(),2),'| prop>stack',(u.prop<u['stack']).sum(),round(-pc(u,'prop','stack').median(),1),'prop>raw',(u.prop<u.raw).sum(),'prop>tuned',(u.prop<u.tuned).sum())
print('\noverlap sets by model x noise worse count /24')
O=D[D.set.isin(A[A>=.1].index)]
g=O.pivot_table(index=['model','noise','set'],columns='m',values='ll');g['w']=g.cl>g.raw
print(g.w.groupby(level=[0,1]).sum().unstack())
g=D.pivot_table(index=['noise','set'],columns='m',values='ll');r={'sym10':.1,'sym20':.2,'sym40':.4}
for n,v in r.items():
    s=g.loc[n];pr=A.reindex(s.index)>v/(1+2*v);print('crossover',n,'agree',((s.cl>s.raw)==pr).sum(),'/36 predicted worse',pr.sum(),'actual',(s.cl>s.raw).sum())
nat=[s for s in __import__('json').load(open('pilot/FRESH_proposed.json'))] if 0 else None
print('\nREAL');T=P(E)
E['src']=E.set.str[:4]
for s,d in E.groupby('src'):
    u=P(d);y=pc(u,'cl','raw');a=P(d,'acc');print(s,len(u),'cl worse',(y>0).sum(),round(y.median(),1),'acc',round(100*(a.cl-a.raw).median(),2),'noise',round(d.noise_rate.mean(),3),'amb',AR.reindex(u.index).min().round(3),AR.reindex(u.index).max().round(3),'prop beats',{b:int((u.prop<u[b]).sum()) for b in ['raw','cl','tuned','caltuned','stack','cl+platt','raw+platt','clean']})
for m,d in E.groupby('model'):
    u=P(d);print(m,'cl worse',(u.cl>u.raw).sum(),{b:(int((u.prop<u[b]).sum()),round(-pc(u,'prop',b).median(),1)) for b in ['tuned','caltuned','stack']})
print(T.mean().sort_values().round(3).to_string())
B=pd.DataFrame({'amb':AR,'harm':pc(T,'cl','raw'),'noise':E.groupby('set').noise_rate.mean(),'false_rm':E[E.m=='cl'].groupby('set').false_rm.mean(),'vs_tuned':-pc(T,'prop','tuned'),'vs_cal':-pc(T,'prop','caltuned')});B['cross']=B.amb>B.noise/(1+2*B.noise)
print(B.round(3).to_string());print(B.drop(columns='cross').corr('spearman').round(2))
E2=P(E,'ece');print('ece vs false_rm',spearmanr(B.false_rm.reindex(E2.index),E2.cl-E2.raw))
