"""Tables of the exploratory extensions (Tables 7 and D1 to D7). Run results/unpack.py first.
    python analysis/ext_tables.py        prints them and writes analysis/tables/Table_*.csv"""
import csv,json,os,re,sys,numpy as np,pandas as pd
H0=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H0); os.chdir(os.path.join(H0,'..'))
from ext_results import lx,V,m_ext
from effects import eff,boot
from results import FR,RE,TE,AF,LAB,MOD,NOI
neg=lambda s:s.replace('-','−'); RIV=['raw','cl','tuned','caltuned','raw+platt','cl+platt','lwcal','stack','rates','irbl']
zero=lambda s:s.replace('−0.0','0.0')
ci=lambda e:zero(neg(f"{e['gain']:.1f} [{e['lo']:.1f}, {e['hi']:.1f}]")); wins=lambda a,b:int((a<b).sum())
def pv(p):
    if p>=.001: return f'{p:.3f}' if p>=.0105 else f'{p:.4f}'
    a,b=f'{p:.1e}'.split('e'); return f'{a} × 10^−{abs(int(b))}^'
J={o['name']:o for o in json.load(open('pilot/FRESH_proposed.json'))}; SPLIT=[s for s in AF.index if J[s]['rule']=='above median']; NAT5=[s for s in AF.index if s not in SPLIT]
pick=lambda d,a:d[d.set.str.startswith(a)]
def T9():
    n,h=lx('NATB'),lx('HUMAN'); k=m_ext().dup_test; nd=k.index[k<=.1]
    G=[('*Natural binary targets*',None),('New datasets, four learners',n),('New datasets, few repeated rows',n[n.set.isin(nd)]),('Main study, natural',FR[FR.set.isin(NAT5)]),('*Targets split at the median*',None),('Main study, split',FR[FR.set.isin(SPLIT)]),('*Mostly natural binary targets*',None),('Replication',TE),('*Human annotation errors*',None),('AlleNoise',pick(RE,'alle')),('CIFAR-10N',pick(RE,'cifar')),('CIFAR-100N, four learners',pick(h,'c100'))]
    o=[['Group','Sets','Worse, clean','Worse, all','Change, %','Fewest wins','Gain over stacking, %','Gain over IRBL, %']]
    for l,d in G:
        if d is None: o.append([l]+['']*7); continue
        t=V(d); z=V(d[d.noise=='none']) if (d.noise=='none').any() else None
        o.append([l,str(len(t)),'–' if z is None else str(wins(z.raw,z.cl)),str(wins(t.raw,t.cl)),zero(neg(f'{100*(t.cl/t.raw-1).median():+.1f}')),str(min(wins(t.prop,t[b]) for b in RIV)),ci(eff(t.prop,t['stack'])),ci(eff(t.prop,t.irbl))])
    return o
EMN=[('irbl','IRBL'),('prop','Repair as fixed'),('na_base','No averaging, three features'),('na_feat','No averaging, all features (ridge)'),('na_trust','No averaging, trusted model added'),('na_forest','No averaging, random forest'),('na_chosen','No averaging, chosen on the audit')]
def emd(): e=lx('EM'); return [V(e[e.set.str.startswith('alle')]),V(e[e.set.str.startswith('cifar')]),V(e[e.set.str.startswith('c100')]),V(e[e.pool=='NATB'])]
def T10():
    D=emd(); o=[['Method']+['Log loss','Wins']*4]
    for m,l in EMN:
        r=[l]
        for t in D: b=t[[k for k,_ in EMN]].mean().min(); x=t[m].mean(); r+=[f'**{x:.3f}**' if abs(x-b)<1e-9 else f'{x:.3f}','–' if m=='irbl' else str(wins(t[m],t.irbl))]
        o.append(r)
    return o
def T11():
    d=lx('COST'); s=d.pivot_table(index='m',columns='model',values='sec'); w=d.pivot_table(index=['set','model'],columns='m',values='sec'); q=w.div(w.raw,axis=0).median(); f=d.groupby('m').fits.first()
    N=[('raw','Untouched data',0),('small_loss','Small-loss deletion',0),('aum','Deletion by area under the margin',0),('cl','Confident learning, deleted',0),('irbl','IRBL',200),('stack','Stacking on audit',200),('no_avg','Repair, no averaging',200),('prop','Repair as fixed',200),('tuned','Audit-tuned deletion',200)]
    return [['Method','Fits','LR','RF','LightGBM','XGBoost','Relative time','Labels checked','Human hours']]+[[l,str(f[m])]+['–' if s.loc[m,k]!=s.loc[m,k] else f'{s.loc[m,k]:.1f}' for k in('lr','rf','lgb','xgb')]+[f'{q[m]:.1f}',str(k),f'{k*30/3600:.1f}'] for m,l,k in N]
def D1():
    t=V(lx('NATB')); return [['Rival','Wins','Gain, % [95% CI]','HL, %','*r*','*p*']]+[[LAB[b],str(e['wins']),ci(e),neg(f"{e['hl']:.1f}"),neg(f"{e['rb']:.2f}"),pv(e['p'])] for b in RIV+['no_avg'] for e in[eff(t.prop,t[b])]]
def D2():
    h=lx('HUMAN'); v=np.where(h.set.str.startswith('c100'),'c100',h.set.str.split('_').str[-1]); o=[['Labels','Tasks','Wrong, %','Deletion worse','Change, %','Untouched','Deletion','Tuned','Platt','Stacking','IRBL','No averaging']]
    for k,l in(('aggre','CIFAR-10N, majority vote'),('random1','CIFAR-10N, annotator 1'),('random2','CIFAR-10N, annotator 2'),('random3','CIFAR-10N, annotator 3'),('worse','CIFAR-10N, worse label'),('c100','CIFAR-100N, coarse classes')):
        g=h[v==k]; t=V(g); o.append([l,str(len(t)),f'{100*g.noise_rate.mean():.1f}',str(wins(t.raw,t.cl)),neg(f'{100*(t.cl/t.raw-1).median():+.1f}')]+[str(wins(t.prop,t[b])) for b in('raw','cl','tuned','raw+platt','stack','irbl','no_avg')])
    return o
MCN=[('raw','Untouched data'),('cl','Confident learning, deleted'),('tuned','Audit-tuned deletion'),('raw+ts','Untouched data, temperature'),('cl+ts','Deletion, temperature'),('stack','Stacking on audit'),('irbl','IRBL'),('prop','Repair (multiclass form)'),('no_avg','Repair, no averaging'),('clean','True labels')]
def D3():
    d=lx('MC'); t=V(d[d.noise!='human']); h=V(d[d.noise=='human']); a=V(d[d.noise!='human'],'ece'); o=[['Method','Ten datasets','ECE, %','Repair wins','C10, vote','C10, annot. 1','C10, worse','C100, coarse']]
    b=t.drop(columns='clean').mean().min(); H=['c10_aggre','c10_random1','c10_worse','c100_coarse']; f=lambda x,y:f'**{x:.3f}**' if x==y else f'{x:.3f}'
    for m,l in MCN: o.append([l,f(t[m].mean(),b),f'{100*a[m].mean():.1f}','–' if m in('prop','clean') else str(wins(t.prop,t[m]))]+[f(h.loc[s,m],h.drop(columns='clean').loc[s].min()) for s in H])
    return o
def D4():
    d=lx('DET'); o=[['Rows deleted by','Log loss','Worse','Precision, %','Correct rows lost, %','Repair wins']]
    for p,l,k in(('FRESH','Main datasets (36)',36),('REAL','Real-error tasks (30)',30)):
        g=d[d.pool==p]; t=V(g); q=V(g,'prec').mean(); r=V(g,'false_rm').mean(); o.append([f'*{l}*']+['']*5); o.append(['Nothing (untouched data)',f'{t.raw.mean():.3f}','–','–','–',str(wins(t.prop_cl,t.raw))])
        for m,n in(('cl','Confident learning'),('oof','Out-of-fold loss, same number'),('small','Small loss, same number'),('aum','Area under the margin, same number'),('oof_rate','Out-of-fold loss, true number'),('small_rate','Small loss, true number'),('aum_rate','Area under the margin, true number')): o.append([n,f'{t[m].mean():.3f}',str(wins(t.raw,t[m])),f'{100*q[m]:.0f}',f'{100*r[m]:.1f}',str(wins(t.prop_cl,t[m]))])
        for m,n in(('prop_cl','Repair with confident-learning flags'),('prop_oof','Repair with out-of-fold flags'),('prop_small','Repair with small-loss flags'),('prop_aum','Repair with margin flags')): o.append([n,f'{t[m].mean():.3f}',str(wins(t.raw,t[m])),'–','–','–' if m=='prop_cl' else str(wins(t.prop_cl,t[m]))])
    return o
def D5():
    a=lx('AUD'); b=V(a[a.M==0]); o=[['Audit','Wrong, %','Labels','Log loss','SD, draws','Over deletion','Wins','Over stacking','Wins']]
    def row(l,w,M,g): t=V(g); c=b.cl.reindex(t.index); s=g[g.m=='prop'].groupby(['set','model','seed']).ll.std().mean(); o.append([l,f'{100*w:g}',str(M),f'{t.prop.mean():.3f}',f'{s:.4f}',ci(eff(t.prop,c)),str(wins(t.prop,c)),ci(eff(t.prop,t['stack'])),str(wins(t.prop,t['stack']))])
    for M in(25,50,100,150,200,400,800): row('Correct answers',0,M,a[(a.type=='none')&(a.M==M)])
    for ty,l in(('random','Random mistakes'),('unsure','Mistakes where unsure')):
        for w in(.01,.025,.05,.1,.15): row(l,w,200,a[(a.type==ty)&(a.wrong==w)&(a.M==200)])
    return o
def D6():
    c=lx('CALIB'); o=[['Method','0.01','0.001','0.0001','Width','Size','Slope','Intercept']]
    for p,l in(('FRESH','Main datasets (36)'),('REAL','Real-error tasks (30)')):
        g=c[c.pool==p]; X={v:V(g,v).median() for v in('ll2','ll','ll4','ece','ece_ad','slope','icept')}; o.append([f'*{l}*']+['']*7)
        for m in('raw','cl','cl+platt','stack','irbl','prop','no_avg','clean'): o.append([LAB[m]]+[f'{X[v][m]:.3f}' for v in('ll2','ll','ll4')]+[f'{100*X[v][m]:.1f}' for v in('ece','ece_ad')]+[f'{X["slope"][m]:.2f}',re.sub('−0.00$','0.00',neg(f'{X["icept"][m]:.2f}'))])
    return o
TABX=dict(T9=(T9,[4.4,.9,1.2,1.2,1.4,1.3,2.7,2.9],8),T10=(T10,[5.0]+[1.55,1.15]*4,8.5),T11=(T11,[4.8,1.1,1.1,1.1,1.6,1.6,1.6,1.7,1.5],8.5),D1=(D1,[5.2,1.3,3.7,1.6,1.4,2.8],8.5),D2=(D2,[3.5,.9,1.2,1.2,1.2,1.5,1.2,.9,.9,1.2,.9,1.4],7.5),D3=(D3,[4.4,1.8,1.2,1.4,1.6,1.8,1.8,2.0],8),D4=(D4,[5.8,1.7,1.4,2.0,2.6,1.9],8.5),D5=(D5,[3.3,1.3,1.1,1.4,1.6,2.7,.9,2.7,1.0],8),D6=(D6,[4.8,1.6,1.6,1.6,1.5,1.5,1.4,1.8],8.5))
GRP=dict(T9=[('',2,0),('Deletion',3,1),('Repair',3,1)],T10=[('',1,0),('AlleNoise (25)',2,1),('CIFAR-10N (5)',2,1),('CIFAR-100N (8)',2,1),('Natural binary (26)',2,1)],T11=[('',2,0),('Seconds',4,1),('',3,0)],D2=[('',3,0),('Deletion',2,1),('Tasks on which the repair is better than',7,1)],D3=[('',1,0),('Natural tables',3,1),('Human labels, log loss',4,1)],D6=[('',1,0),('Log loss, clipped at',3,1),('ECE, %, bins of equal',2,1),('Recalibration',2,1)])
if __name__=='__main__':
    os.makedirs('analysis/tables',exist_ok=True); clean=lambda c:re.sub(r'\^|\*','',c)
    for k,(f,w,s) in TABX.items():
        if k=='T9': continue   # replaced by Table 6 (compare.py)
        R=f(); n=dict(T10='7',T11='D7').get(k,k); print('\nTable',n); [print(' | '.join(r)) for r in R]
        with open(f'analysis/tables/Table_{n}.csv','w',newline='',encoding='utf-8-sig') as g: csv.writer(g,lineterminator='\n').writerows([[clean(c) for c in r] for r in R])
    e=lx('EM'); g=e.groupby(np.where(e.set.str.startswith('alle'),'alle',np.where(e.set.str.startswith('cifar'),'cifar',np.where(e.pool=='HUMAN','c100','natb')))); print(g[['learned','skew','auc_po','flag_prec']].mean().round(3))
