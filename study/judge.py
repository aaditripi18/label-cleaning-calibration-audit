"""Verdicts for the locked hypotheses. usage: judge.py            (needs complete FRESH and REAL runs and matching hashes)
          judge.py --dry DIR AMB.csv     (code test on DEV output; prints numbers, gives no verdict)"""
import sys,glob,hashlib,os,json,numpy as np,pandas as pd; from scipy.stats import wilcoxon,spearmanr
dry='--dry' in sys.argv; R='results/study/'
def H(f): return hashlib.sha256(open(f,'rb').read()).hexdigest()
def read(d): return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(d+'/*.csv'))],ignore_index=True)
def holm(p): p=np.array(p,float); o=np.argsort(p); q=np.maximum.accumulate(p[o]*np.arange(len(p),0,-1)); r=np.empty(len(p)); r[o]=np.minimum(q,1); return r
P=lambda d,v='ll':d.pivot_table(index='set',columns='m',values=v)
def worse(t,a,b): x=t[b]-t[a]; return int((x>0).sum()),(wilcoxon(x,alternative='greater').pvalue if (x!=0).any() else 1.)   # b worse than a
def rivals(t,B,need):
    c=[worse(t,'prop',b) for b in B]; h=holm([x[1] for x in c])
    for b,x,q in zip(B,c,h): print(f'    vs {b:<10} better on {x[0]}/{len(t)}  Holm p {q:.1e}  median {100*(1-t.prop/t[b]).median():+.1f}%')
    return all(x[0]>=need for x in c) and h.max()<.001
V={}
def say(k,ok,s): V[k]=bool(ok); print(f'{k}: {s}'+('' if dry else '  -> '+('SUPPORTED' if ok else 'NOT SUPPORTED')))
if dry: D=read(sys.argv[2]); A=pd.read_csv(sys.argv[3]).set_index('set').m
else:
    bad=[l.split()[1] for l in open('study/HASHES.txt') if l.strip() and H(l.split()[1])!=l.split()[0]]; assert not bad,('changed since the lock',bad)
    D=read(R+'FRESH'); E=read(R+'REAL'); A=pd.read_csv(R+'ambiguity_FRESH.csv').set_index('set').m; AR=pd.read_csv(R+'ambiguity_REAL.csv').set_index('set').m
    c=['set','noise','model','seed']; assert len(D[c].drop_duplicates())==36*6*5*5 and len(E[c].drop_duplicates())==30*5*5,'run not complete'; assert not D.ll.isna().any() and not E.ll.isna().any()
N=D.set.nunique(); f=lambda q:int(np.ceil(q*N/36)); t=P(D); z=P(D[D.noise=='none']); print('sets',N,'cells',len(D[['set','noise','model','seed']].drop_duplicates()))
n,p=worse(z,'raw','cl'); say('H1a',n>=f(27) and p<.001,f'clean labels, deletion worse on {n}/{N}, p {p:.1e}, median {100*(z.cl/z.raw-1).median():+.1f}%')
a=A.reindex(t.index); assert a.notna().all(); h=t[a>=.10]; n,p=worse(h,'raw','cl') if len(h) else (0,1.); say('H1b',len(h)>=15 and n>=.8*len(h) and p<.001,f'overlapping sets {len(h)}, deletion worse on {n}, p {p:.1e}, median {100*(h.cl/h.raw-1).median():+.1f}%')
q=P(D,'acc'); x=100*(q.cl-q.raw).median(); say('H2',abs(x)<=1,f'median accuracy change {x:+.2f} points')
e=P(D,'ece'); fr=D[D.m=='cl'].groupby('set').false_rm.mean(); s=spearmanr(fr.reindex(e.index),e.cl-e.raw); say('H3',s[0]>=.6 and s[1]<.001,f'rho {s[0]:.2f}, p {s[1]:.1e}')
s=spearmanr(a,t.cl/t.raw-1); say('H4',s[0]>=.5 and s[1]<.001,f'rho {s[0]:.2f}, p {s[1]:.1e}')
print('H5 rivals'); ok=rivals(t,['raw','cl','tuned','caltuned'],f(27)); say('H5',ok,'all comparisons above')
print('H6 rivals'); ok=rivals(t,['raw+platt','cl+platt','lwcal','stack','rates','irbl'],f(24)); say('H6',ok,'all comparisons above')
x=100*(z.prop/z.raw-1).median(); say('H7',x<=1,f'no added noise, median log-loss change {x:+.2f}%')
if not dry:
    T=P(E); K=len(T); s=spearmanr(AR.reindex(T.index),T.cl/T.raw-1); say('H8',K>=20 and s[0]>=.5 and s[1]<.001,f'REAL {K} tasks, rho {s[0]:.2f}, p {s[1]:.1e}')
    print('H9 rivals'); ok=rivals(T,['raw','cl','tuned','caltuned'],.75*K); say('H9',K>=20 and ok,'all comparisons above')
    json.dump(V,open(R+'verdicts.json','w'),indent=1); print(sum(V.values()),'of',len(V),'supported')
print(t.mean().sort_values().round(4).to_string())
