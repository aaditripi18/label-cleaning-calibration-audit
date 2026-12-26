"""Loads the locked results once and computes every number, table and figure input used in the paper."""
import os,glob,json,pickle,pandas as pd,numpy as np
from scipy.stats import wilcoxon,spearmanr
H=os.path.dirname(os.path.abspath(__file__));ROOT=os.path.join(H,'..')
os.makedirs(os.path.join(ROOT,'logs'),exist_ok=True)
def rd(s):
    c=os.path.join(ROOT,'logs',f'{s}.pkl')
    if not os.path.exists(c):
        L=[]
        for f in sorted(glob.glob(os.path.join(ROOT,'results','study',s,'*.csv'))):
            x=pd.read_csv(f)
            if s=='SWEEP':x['ask']=int(f[:-4].split('_')[-2])
            L.append(x)
        pd.concat(L,ignore_index=True).to_pickle(c)
    return pd.read_pickle(c)
FR,RE,TE,SW=(rd(s) for s in('FRESH','REAL','TEST','SWEEP'))
am=lambda s:pd.read_csv(os.path.join(ROOT,'results','study',f'ambiguity_{s}.csv')).set_index('set').m
AF,AR,AT=am('FRESH'),am('REAL'),am('TEST')
P=lambda d,v='ll':d.pivot_table(index='set',columns='m',values=v)
def holm(p):p=np.array(p,float);o=np.argsort(p);q=np.maximum.accumulate(p[o]*np.arange(len(p),0,-1));r=np.empty(len(p));r[o]=np.minimum(q,1);return r
def worse(t,a,b):x=t[b]-t[a];return int((x>0).sum()),wilcoxon(x,alternative='greater').pvalue,100*(t[b]/t[a]-1).median()
def rivals(t,B):
    c=[worse(t,'prop',b) for b in B];h=holm([x[1] for x in c]);return {b:(x[0],q,100*(1-t.prop/t[b]).median()) for b,x,q in zip(B,c,h)}
LAB={'raw':'Untouched data','clean':'True labels (upper bound)','random':'Random deletion','cl':'Confident learning, deleted','half':'Classification filter','margin':'Margin filter','enn':'Nearest-neighbour vote','relabel':'Relabelling flagged rows','tuned':'Audit-tuned deletion','caltuned':'Audit-tuned, calibrated detector','cl+iso':'Deletion, then isotonic map','raw+platt':'Untouched data, Platt on audit','cl+platt':'Deletion, Platt on audit','lwcal':'LWCal','stack':'Stacking on audit','rates':'Noise-rate inversion','irbl':'IRBL','prop':'Audit-based repair (proposed)','no_avg':'No averaging','no_refit':'No refit','no_map':'No calibration map','srs':'Simple random audit','one_round':'One round'}
MOD={'lr':'Logistic regression','rf':'Random forest','lgb':'LightGBM','xgb':'XGBoost','cat':'CatBoost'}
NOI={'none':'None added','sym10':'Symmetric 10%','sym20':'Symmetric 20%','sym40':'Symmetric 40%','asym':'Uneven (30% / 5%)','bnd':'Boundary (15%)'}
H5=['raw','cl','tuned','caltuned'];H6=['raw+platt','cl+platt','lwcal','stack','rates','irbl']
D=json.load(open(os.path.join(H,'datasets.json')))
N=dict(npz_asp='asp',npz_ctg='Cardiotocography',npz_dropout='Student dropout',npz_drybean='Dry bean',npz_wine='Wine quality',npz_abalone='Abalone',npz_airfoil='Airfoil self-noise',npz_ccpp='Combined cycle power plant',npz_concrete='Concrete strength',npz_crime='Communities and crime',npz_seoulbike='Seoul bike demand',npz_supercon='Superconductivity',npz_grid='Electrical grid stability',npz_banknote='Banknote authentication',npz_phishing='Phishing websites',npz_bankruptcy='Bankruptcy',npz_adult='Adult',npz_credit='Credit card default',npz_spambase='Spambase',npz_rice='Rice',npz_qsar='QSAR',npz_magic='MAGIC telescope')
if __name__=='__main__':
    e=P(FR,'ece');t=P(FR);print('ECE crossover agreement, symmetric noise, FRESH and TEST')
    for nm,F,A in(('FRESH',FR,AF),('TEST',TE,AT)):
        for v in('ll','ece','brier'):
            for n,r in(('sym10',.1),('sym20',.2),('sym40',.4)):
                s=P(F[F.noise==n],v);p=A.reindex(s.index)>r/(1+2*r);w=s.cl>s.raw;print(nm,v,n,'agree',int((w==p).sum()),'pred',int(p.sum()),'actual',int(w.sum()))
    # ratio of ECE rise to deleted share
    z=FR[FR.noise=='none'];q=z.pivot_table(index=['set','model'],columns='m',values='ece');g=z[z.m=='cl'].groupby(['set','model']).false_rm.mean();print('ratio by learner, clean',((q.cl-q.raw)/g)[g>.01].groupby('model').median().round(2).to_dict())
    print('removed share',FR[FR.m=='cl'].groupby('noise')[['removed','false_rm','noise_rate']].mean().round(3))
    c=FR[FR.m=='cl'];print('share of deletions that were correct',(c.false_rm/c.removed).groupby(c.noise).median().round(2).to_dict())
    print(pd.concat({v:P(FR,v).mean() for v in('ll','brier','ece','cost','acc','auc')},axis=1).sort_values('ll').round(4).to_string())
    print('REAL');print(pd.concat({v:P(RE,v).mean() for v in('ll','brier','ece','cost','acc','auc')},axis=1).sort_values('ll').round(4).to_string())
    for b in('one_round','no_avg','no_refit','no_map','srs'):print(b,worse(t,'prop',b),worse(P(RE),'prop',b),worse(P(TE),'prop',b))
    print('time',FR.groupby('model').sec.max().round(0).to_dict(),'median cell',FR.groupby(['set','noise','model','seed']).sec.max().groupby('model').median().round(0).to_dict())
    print('clean gap closed: median',((t.raw-t.prop)/(t.raw-t.clean)).median().round(2))
    print({n:{b:(rivals(P(RE[RE.model==n]),['stack'])['stack'][0]) for b in['stack']} for n in MOD})
