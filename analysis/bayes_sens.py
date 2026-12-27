"""Sensitivity of H1b, H4, H8 and the crossover rule to the Bayes-error estimator (post hoc). Input: results/ext2/bayes_error.csv."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from results import *;from ext_results import lx,V as VV
BE=pd.read_csv(os.path.join(ROOT,'results','ext2','bayes_error.csv'))
ES=dict(locked='LightGBM, beta map (as fixed)',rf='Random forest, out-of-bag, beta map',knn='25 nearest neighbours, beta map',lr='Logistic regression, beta map',err='Out-of-fold error rate of LightGBM')
RT=dict(sym10=.1,sym20=.2,sym40=.4);ch=lambda t:100*(t.cl/t.raw-1)
def sens():
    o={};Q={p:BE[BE.pool==p].set_index('set') for p in('FRESH','TEST','NATB','REAL')};n=lx('NATB');G=dict(FRESH=FR,TEST=TE,NATB=n)
    for e in ES:
        r={}
        for p,F in G.items():
            t=P(F);A=Q[p][e].reindex(t.index);h=A>=.1;r[p]=dict(med=A.median(),high=int(h.sum()),worse=int((t.cl>t.raw)[h].sum()),low=int((~h).sum()),lworse=int((t.cl>t.raw)[~h].sum()),rho=spearmanr(A,ch(t))[0],p1=worse(t[h],'raw','cl')[1],ph=spearmanr(A,ch(t))[1])
            for v in('ll','ece'):r[p][v]=[int(((A>RT[k]/(1+2*RT[k]))==(s.cl>s.raw)).sum()) for k in RT for s in[P(F[F.noise==k],v)]]
        T=P(RE);A=Q['REAL'][e].reindex(T.index);r['REAL']=dict(rho=spearmanr(A,ch(T))[0],p=spearmanr(A,ch(T))[1]);o[e]=r
    return o
def C7():
    S=sens();s=lambda x:f'{x:.2f}'.replace('-','−');o=[['Estimator','Median, %','At least 0.10','Deletion worse','H4','10%','20%','40%','10%','20%','40%','H4','H8']]
    for e,l in ES.items():m=S[e]['FRESH'];o.append([l,f"{100*m['med']:.1f}",str(m['high']),str(m['worse']),s(m['rho'])]+[str(x) for x in m['ll']+m['ece']]+[s(S[e]['TEST']['rho']),s(S[e]['REAL']['rho'])])
    return o
if __name__=='__main__':
    for e,r in sens().items():print(e,{p:{k:(np.round(v,3) if not isinstance(v,list) else v) for k,v in x.items()} for p,x in r.items()})
    print(BE.groupby('pool')[list(ES)].corr('spearman').xs('locked',level=1).round(2));print(*C7(),sep='\n')
    import csv;os.makedirs(os.path.join(ROOT,'analysis','tables'),exist_ok=True)
    with open(os.path.join(ROOT,'analysis','tables','Table_C7.csv'),'w',newline='',encoding='utf-8-sig') as f:csv.writer(f,lineterminator='\n').writerows(C7())
