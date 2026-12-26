import sys,numpy as np,pandas as pd,json,hashlib; from scipy.stats import wilcoxon,spearmanr
def H(f): return hashlib.sha256(open(f,'rb').read()).hexdigest()
if len(sys.argv)>2:
    bad=[l for l in open('pilot/HASHES.txt') if l.strip() and H(l.split()[1])!=l.split()[0]]; print('hash check','OK' if not bad else bad)
d=pd.read_csv(sys.argv[1]); N=int(sys.argv[2]) if len(sys.argv)>2 else d.set.nunique(); piv=lambda e,v:e.pivot_table(index='set',columns='m',values=v); V={}
def c(P,a,b): x=(P[b]-P[a]); return (x>0).sum()/N,wilcoxon(x,alternative='greater').pvalue,(x>0).sum()
def holm(p): p=np.array(p); o=np.argsort(p); q=np.maximum.accumulate(p[o]*np.arange(len(p),0,-1)); r=np.empty(len(p)); r[o]=np.minimum(q,1); return r
z=d[d.noise=='none']; Z=piv(z,'ll'); s,p,n=c(Z,'raw','cl'); m=(Z.cl/Z.raw-1).median(); pl={k:c(piv(e,'ll'),'raw','cl')[1] for k,e in z.groupby('model')}
print('sets',d.set.nunique(),'of',N); print('B1',n,'share',round(s,3),'median rise',round(m,3),'p',p,pl); V['B1']=s>=.8 and m>=.1 and p<.001 and max(pl.values())<.001
s,p,n=c(Z,'random','cl'); print('B2',n,round(s,3),p); V['B2']=s>=.8 and p<.001
A=piv(z,'acc'); a=100*(A.cl-A.raw).median(); print('B3 accuracy change, points',round(a,3)); V['B3']=abs(a)<=.5
e=piv(z,'ece'); r=z.groupby('set').false_rm.mean(); rho=spearmanr(r,e.cl-e.raw); print('B4',rho[0],rho[1],'deleted correct share median',round(r.median(),4)); V['B4']=rho[0]>=.6 and rho[1]<.001
B=['raw','cl','cl+iso','raw+platt','cl+platt','stack','rates','irbl']
for nm,v,t in(('B5','ll',.75),('B7','cost',.7)):
    P=piv(d,v); R=[c(P,'prop',b) for b in B]; h=holm([x[1] for x in R]); print(nm,P.mean().round(4).to_dict()); [print('   ',b,x[2],round(x[0],3),f'{q:.2e}',f'median {100*(1-P.prop/P[b]).median():.1f}% lower') for b,x,q in zip(B,R,h)]; V[nm]=all(x[0]>=t for x in R) and max(h)<.001
q={(k,b):c(piv(g,'ll'),'prop',b) for k,g in d.groupby('model') for b in('raw+platt','cl+platt','stack')}; print('B6',{k:(x[2],f'{x[1]:.1e}') for k,x in q.items()}); V['B6']=max(x[1] for x in q.values())<.001
w=(Z.prop<=1.02*Z.raw).sum()/N; print('B8',round(w,3)); V['B8']=w>=.9
print({k:'PASS' if V[k] else 'FAIL' for k in sorted(V)}); print('VERDICT','PASSED' if all(V.values()) else 'REJECTED')
