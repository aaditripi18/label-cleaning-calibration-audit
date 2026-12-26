"""TEST replication (same measures as the locked hypotheses, no verdicts) and the secondary sweeps."""
import sys; sys.path.insert(0,'study')
import glob,pandas as pd,numpy as np
from scipy.stats import wilcoxon,spearmanr
R='results/study/'
rd=lambda s:pd.concat([pd.read_csv(f) for f in sorted(glob.glob(R+s+'/*.csv'))],ignore_index=True)
P=lambda d,v='ll':d.pivot_table(index='set',columns='m',values=v)
D=rd('TEST');A=pd.read_csv(R+'ambiguity_TEST.csv').set_index('set').m
print('TEST cells',len(D[['set','noise','model','seed']].drop_duplicates()),'sets',D.set.nunique(),'nan',D.ll.isna().sum())
def w(t,a,b): x=t[b]-t[a]; return f'{(x>0).sum()}/{len(t)} p {wilcoxon(x,alternative="greater").pvalue:.1e} med {100*(t[b]/t[a]-1).median():+.1f}%'
t=P(D);z=P(D[D.noise=='none']);a=A.reindex(t.index);assert a.notna().all()
print('H1a',w(z,'raw','cl'));h=t[a>=.1];print('H1b',w(h,'raw','cl'))
q=P(D,'acc');print('H2',round(100*(q.cl-q.raw).median(),2))
e=P(D,'ece');fr=D[D.m=='cl'].groupby('set').false_rm.mean().reindex(e.index);print('H3 %.2f p %.1e'%tuple(spearmanr(fr,e.cl-e.raw)));print('H4 %.2f p %.1e'%tuple(spearmanr(a,t.cl/t.raw-1)))
for b in ['raw','cl','tuned','caltuned','raw+platt','cl+platt','lwcal','stack','rates','irbl']:
    x=t[b]-t.prop;print('  prop vs',b,f'{(x>0).sum()}/36 p {wilcoxon(x,alternative="greater").pvalue:.1e} gain {100*(1-t.prop/t[b]).median():+.1f}%')
print('H7',round(100*(z.prop/z.raw-1).median(),2))
print('overall cl worse: ll',w(t,'raw','cl'),'| ece',(e.cl>e.raw).sum(),'| brier',(P(D,'brier').cl>P(D,'brier').raw).sum())
for c in ['model','noise']:
    for g,d in D.groupby(c): u=P(d);print(' ',c,g,'cl worse',(u.cl>u.raw).sum(),'prop beats stack',(u.prop<u['stack']).sum())
L=[]
for f in sorted(glob.glob(R+'SWEEP/*.csv')): x=pd.read_csv(f); x['ask']=int(f[:-4].split('_')[-2]); L.append(x)
S=pd.concat(L,ignore_index=True); print('\nSWEEP cells',len(L),'nan',S.ll.isna().sum(),'methods',sorted(S.m.unique()))
cap=S[S.M!=S.ask][['set','ask','M']].drop_duplicates();print('audit capped at half the training rows:',cap.values.tolist())
C=[b for b in ['raw','cl','tuned','stack','srs','prop'] if b in set(S.m)]
for k,d in S.groupby(['noise','ask','wrong']):
    u=P(d);print(k,'mean',u.mean()[C].round(4).to_dict(),'| prop wins /12',{b:int((u.prop<u[b]).sum()) for b in C[:-1]},'| gain vs raw %.1f%% vs stack %.1f%%'%(100*(1-u.prop/u.raw).median(),100*(1-u.prop/u['stack']).median()))
