"""Rebuilds every results table of the paper from the per-run files (run results/unpack.py first). Tables 1, 2 and 8 of the paper are text and are not included. Table 6 is in compare.py, Table C7 in bayes_sens.py and Tables 7 and D1 to D7 in ext_tables.py.
    python analysis/tables.py        writes analysis/tables/Table_*.csv"""
import csv,json,os,re,sys,warnings;warnings.simplefilter('ignore')
H0=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,H0);os.chdir(os.path.join(H0,'..'))
from results import *
neg=lambda s:s.replace('-','−')
def pv(p):
    if p>=.001:return f'{p:.3f}' if p>=.0105 else f'{p:.4f}'
    a,b=f'{p:.1e}'.split('e');return f'{a} × 10^−{abs(int(b))}^'
g4=['set','noise','model','seed'];FRg,REg,TEg=(F.groupby(g4).size() for F in(FR,RE,TE))
t,u,T=P(FR),P(TE),P(RE);z=P(FR[FR.noise=='none']);AF,AT,AR=AF.reindex(t.index),AT.reindex(u.index),AR.reindex(T.index);W=worse;pcl=lambda t:100*(t.cl/t.raw-1)
RV=lambda t:{**rivals(t,H5),**rivals(t,H6)}
dacc=lambda F:100*(P(F,'acc').cl-P(F,'acc').raw).median();h4=lambda F,A:spearmanr(A,pcl(P(F)))
def h3(F):e=P(F,'ece');return spearmanr(F[F.m=='cl'].groupby('set').false_rm.mean().reindex(e.index),e.cl-e.raw)
gap=lambda t:((t.raw-t.prop)/(t.raw-t.clean)).median()
h7=lambda F=FR:(lambda z:100*(z.prop/z.raw-1).median())(P(F[F.noise=='none']))
def ratio(m):
    F=FR[(FR.noise=='none')&(FR.model==m)];e=P(F,'ece');return neg(f"{((e.cl-e.raw)/F[F.m=='cl'].groupby('set').false_rm.mean().reindex(e.index)).median():.2f}")
RATE=dict(sym10=.1,sym20=.2,sym40=.4)
def cx(n,v='ll',F=FR,A=AF):s=P(F[F.noise==n],v);p=A.reindex(s.index)>RATE[n]/(1+2*RATE[n]);w=s.cl>s.raw;return int((p==w).sum()),int(p.sum()),int(w.sum())
def SWm(M,w,n='sym20',m='prop'):return P(SW[(SW.ask==M)&(SW.wrong==w)&(SW.noise==n)])[m].mean()
SH={'G4548':'Buzz, Tom’s Hardware','G43751':'Solar radiation','G43752':'Campus gym','F44143':'NYC green taxi','F44963':'Protein tertiary structure','F42571':'Allstate claims','F44993':'Health insurance','F44983':'Miami housing','F44992':'FPS benchmark','F44975':'Wave energy','F42731':'House sales','G43927':'Avocado sales','F42225':'Diamonds','F537':'Houses','F574':'House 16H','G198':'Delta elevators','G23515':'Sulfur','G503':'Wind','G44026':'FIFA','npz_asp':'ASP-POTASSCO','G43430':'CS:GO rounds','G43635':'League of Legends','G43439':'Medical no-shows','G1475':'Theorem proving','G43455':'Sloan sky survey DR16','G41027':'Jungle chess','F4135':'Amazon access','G40922':'Run or walk','G43947':'KDD Cup 2009 upselling','G45074':'Shipping'}
nice=lambda s:SH.get(s) or N.get(s) or D['openml'][s]['name']
UCI=dict(npz_ctg=193,npz_dropout=697,npz_drybean=602,npz_wine=186,npz_abalone=1,npz_airfoil=291,npz_ccpp=294,npz_concrete=165,npz_crime=183,npz_seoulbike=560,npz_supercon=464,npz_grid=471,npz_banknote=267,npz_phishing=327,npz_bankruptcy=572,npz_adult=2,npz_credit=350,npz_spambase=94,npz_rice=545,npz_qsar=254,npz_magic=159)
src=lambda s:'ASlib' if s=='npz_asp' else f'UCI {UCI[s]}' if s in UCI else f'OpenML {s[1:]}'
def T2():
    V=json.load(open('results/study/verdicts.json'));ok=lambda k:'**Supported**' if V[k] else '**Not supported**'
    a=W(z,'raw','cl');b=W(t[AF>=.1],'raw','cl');A,B=h3(FR),h4(FR,AF);C=spearmanr(AR,pcl(T));x,y,q=rivals(t,H5),rivals(t,H6),rivals(T,H5);mx=lambda d:pv(max(v[1] for v in d.values()))
    return [['','Claim','Bar','Result','Verdict'],
    ['H1a','With no added noise, CL deletion worsens the log loss','27 of 36 datasets, *p* < 0.001',f'{a[0]} of 36, *p* = {pv(a[1])}',ok('H1a')],
    ['H1b','Over all noise settings, it worsens the log loss where the Bayes error is at least 0.10','80% of such datasets, *p* < 0.001',f'{b[0]} of {int((AF>=.1).sum())}, *p* = {pv(b[1])}',ok('H1b')],
    ['H2','Accuracy hardly changes','Median change within 1 point',f'{dacc(FR):+.2f} points',ok('H2')],
    ['H3','The rise in calibration error follows the share of correct rows deleted','Correlation 0.6, *p* < 0.001',f'{A[0]:.2f}, *p* = {pv(A[1])}',ok('H3')],
    ['H4','Harm to the log loss grows with the Bayes error','Correlation 0.5, *p* < 0.001',f'{B[0]:.2f}, *p* = {pv(B[1])}',ok('H4')],
    ['H5','The repair beats untouched data, CL deletion and both audit-tuned deletion rules','27 of 36 each, *p* < 0.001',f'{min(v[0] for v in x.values())} of 36 each, *p* = {mx(x)}',ok('H5')],
    ['H6','The repair beats both Platt variants, LWCal, stacking, noise-rate inversion and IRBL','24 of 36 each, *p* < 0.001',f'{min(v[0] for v in y.values())} to 36 of 36, *p* = {mx(y)}',ok('H6')],
    ['H7','With no added noise, the repair does not harm the log loss','Median at most 1% higher',neg(f'{h7():.1f}')+'%',ok('H7')],
    ['H8','H4 holds for real errors','Correlation 0.5, *p* < 0.001',f'{C[0]:.2f}, *p* = {pv(C[1])}',ok('H8')],
    ['H9','On real errors, the repair beats the four rivals of H5','75% of 30 tasks each, *p* < 0.001',f'{q["raw"][0]}, {q["cl"][0]}, {q["tuned"][0]} and {q["caltuned"][0]} of 30, *p* = {mx(q)}',ok('H9')]]
MS=['clean','prop','stack','cl+platt','caltuned','tuned','raw+platt','irbl','rates','cl+iso','raw','random','lwcal','enn','cl','relabel','margin','half']
from effects import eff
ci=lambda e,d=1:neg(f"{e['gain']:.{d}f} [{e['lo']:.{d}f}, {e['hi']:.{d}f}]").replace('−0.0','0.0')
def T3():
    X={v:P(FR,v).mean() for v in('ll','brier','ece','cost','acc','auc')};o=[['Method','Log loss','Change, % [95% CI]','Worse','Brier','ECE, %','Cost','Acc., %','AUC']]
    def ch(m):
        a=100*(t[m]/t.raw-1);from effects import boot;l,h=boot(a);return neg(f'{a.median():+.1f} [{l:.1f}, {h:.1f}]').replace('−0.0 ','0.0 ')
    for m in MS:
        c=[LAB[m],f'{X["ll"][m]:.3f}','–' if m=='raw' else ch(m),'–' if m=='raw' else str(W(t,'raw',m)[0]),f'{X["brier"][m]:.3f}',f'{100*X["ece"][m]:.1f}',f'{X["cost"][m]:.4f}',f'{100*X["acc"][m]:.1f}',f'{X["auc"][m]:.3f}'];o.append([f'**{x}**' for x in c] if m=='prop' else c)
    return o
def effrows(t,B,lab,a='prop',p=None):
    o=[]
    for m in B:e=eff(t[a],t[m]);o.append([lab(m),str(e['wins']),ci(e),neg(f"{e['hl']:.1f}"),neg(f"{e['rb']:.2f}"),pv(p[m][1] if p else e['p'])])
    return o
def T4():
    o=[['Rival','Wins','Gain, % [95% CI]','HL, %','*r*','*p*']]
    for q,l in((t,'Main study, 36 datasets'),(u,'Replication, 36 datasets'),(T,'Real annotation errors, 30 tasks')):o+=[[f'*{l}*']+['']*5]+effrows(q,H5+H6,lambda m:LAB[m],p=RV(q))
    return o
def T5():
    I={s:T.index[T.index.str.startswith(s)] for s in('alle','cifar')};q=lambda s,v='ll':P(RE,v).loc[I[s]];c=RE[RE.m=='cl'];o=[['Quantity','AlleNoise (25 tasks)','CIFAR-10N (5 tasks)']];add=lambda l,f:o.append([l]+[f(s) for s in I])
    nr=pd.Series({o['name']:o['wrong'] for o in RJ})
    add('Wrong labels, %, range',lambda s:f'{100*nr[I[s]].min():.0f} to {100*nr[I[s]].max():.0f}');add('Estimated Bayes error, %, range',lambda s:f'{100*AR[I[s]].min():.0f} to {100*AR[I[s]].max():.0f}')
    add('Rows deleted by confident learning, %, mean',lambda s:f'{100*c[c.set.isin(I[s])].removed.mean():.1f}');add('Correct rows among those deleted, %, median',lambda s:f'{100*(c.false_rm/c.removed)[c.set.isin(I[s])].median():.0f}')
    add('Deletion worsens the log loss, tasks',lambda s:str(W(q(s),'raw','cl')[0]));add('Change in log loss from deletion, %, median',lambda s:neg(f'{W(q(s),"raw","cl")[2]:+.1f}'));add('Deletion worsens the calibration error, tasks',lambda s:str(W(q(s,'ece'),'raw','cl')[0]))
    for b in H5+['stack','irbl','no_avg']:add('Repair better than: '+{'no_avg':'repair without averaging'}.get(b,LAB[b][0].lower()+LAB[b][1:] if b!='irbl' else 'IRBL'),lambda s:str(int((q(s).prop<q(s)[b]).sum())))
    for b in('raw','cl','caltuned','stack','irbl','prop','clean'):add('Mean log loss: '+(LAB[b][0].lower()+LAB[b][1:] if b!='irbl' else 'IRBL'),lambda s:f'{q(s)[b].mean():.3f}')
    return o
def T6():
    o=[['Variant','Mean log loss, main','Wins','Gain','Wins','Gain','Wins','Gain']];n=dict(no_avg='No averaging with the untouched model',no_refit='No refit: calibration map only',no_map='No calibration map',one_round='One round',srs='Simple random audit')
    for m in n:o.append([n[m],f'{t[m].mean():.4f}']+[c for q in(t,u,T) for c in(str(int((q.prop<q[m]).sum())),neg(f'{100*(1-q.prop/q[m]).median():.1f}').replace('−0.0','0.0'))])
    o.insert(1,['Full repair',f'{t.prop.mean():.4f}']+['–']*6);return o
def T7():
    zu=P(TE[TE.noise=='none']);o=[['Measure','Main study','Replication']];f=lambda v:f'{v[0]} ({neg(f"{v[2]:+.1f}")}%)'
    o+=[['Worse log loss, no added noise (median change)',f(W(z,'raw','cl')),f(W(zu,'raw','cl'))],['Worse log loss, all settings (median change)',f(W(t,'raw','cl')),f(W(u,'raw','cl'))]]
    a,b=t[AF>=.1],u[AT>=.1];o.append(['Worse log loss, Bayes error at least 0.10',f'{W(a,"raw","cl")[0]} of {len(a)}',f'{W(b,"raw","cl")[0]} of {len(b)}'])
    for v,l in(('ece','calibration error'),('brier','Brier score')):o.append([f'Worse {l}, all settings',str(W(P(FR,v),'raw','cl')[0]),str(W(P(TE,v),'raw','cl')[0])])
    o+=[['Median change in accuracy, points',f'{dacc(FR):+.2f}',f'{dacc(TE):+.2f}'],['Correct rows deleted and calibration change, correlation',f'{h3(FR)[0]:.2f}',f'{h3(TE)[0]:.2f}'],['Bayes error and log loss change, correlation',f'{h4(FR,AF)[0]:.2f}',f'{h4(TE,AT)[0]:.2f}'],['Repair better than each of ten rivals, datasets']+[f'{min(v[0] for v in RV(q).values())} to 36' for q in(t,u)],['Median gain over stacking, %']+[f'{RV(q)["stack"][2]:.1f}' for q in(t,u)],['Median log loss change of the repair, no added noise, %',neg(f'{h7():.1f}'),neg(f'{h7(TE):.1f}')]]
    return o
SC=[('sym20',m,0.,f'{m} labels') for m in(50,100,200,400,800)]+[('sym20',200,.05,'200 labels, 5% of answers wrong'),('sym20',200,.1,'200 labels, 10% of answers wrong'),('sub',200,0.,'200 labels, noise in one subgroup')]
sw=lambda n,a,w:P(SW[(SW.noise==n)&(SW.ask==a)&(SW.wrong==w)])
def T8():
    o=[['Condition','Untouched data','Deletion','Audit-tuned deletion','Stacking','Gain over stacking, %']]
    for n,a,w,l in SC:q=sw(n,a,w);o.append([l]+[str(int((q.prop<q[b]).sum())) for b in('raw','cl','tuned','stack')]+[f'{100*(1-q.prop/q["stack"]).median():.1f}'])
    return o
def C6():
    K=('raw','cl','raw+platt','tuned','stack','prop');o=[['Condition']+['Untouched data','Deletion','Platt on audit','Audit-tuned','Stacking','Repair']]
    for n,a,w,l in SC:q=sw(n,a,w).mean();o.append([l]+[f'{q[k]:.4f}' if k!='prop' else f'**{q[k]:.4f}**' for k in K])
    return o
def B1():
    J={o['name']:o for o in json.load(open('pilot/FRESH_proposed.json'))};return [['Dataset','Source','Type','Rows','Features','Smaller class, %','Bayes error, %']]+[[nice(s),src(s),'C' if J[s]['rule']!='above median' else 'R',f"{J[s]['rows']:,}",str(J[s]['features']),f"{100*J[s]['minority']:.0f}",f'{100*AF[s]:.1f}'] for s in sorted(AF.index,key=lambda s:nice(s).lower())]
def B2():
    P2={os.path.basename(f)[:-4]:f for f in json.load(open('pilot/SPLIT.json'))['TEST']};c='analysis/test_sizes.json'
    if not os.path.exists(c):
        q={}
        for s,f in P2.items():Z=np.load(f,allow_pickle=True);_,k=np.unique(Z['y'],return_counts=True);assert len(k)==2;q[s]=[len(Z['y']),Z['X'].shape[1],k.min()/k.sum()]
        json.dump(q,open(c,'w'))
    q=json.load(open(c));return [['Dataset','Source','Rows','Features','Smaller class, %','Bayes error, %']]+[[nice(s),src(s),f'{q[s][0]:,}',str(q[s][1]),f'{100*q[s][2]:.0f}',f'{100*AT[s]:.1f}'] for s in sorted(AT.index,key=lambda s:nice(s).lower())]
CF=['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck'];RJ=json.load(open('study/REAL.json'));RN={}
for o_ in RJ:RN[o_['name']]=f"A{int(o_['name'][4:])+1}" if o_['src']=='allenoise' else f"I{int(o_['name'][5:])+1}"
NX={'kr-vs-kp':'King-rook against king-pawn','mushroom':'Mushroom','sick':'Thyroid disease (sick)','jm1':'Software defects JM1','kc1':'Software defects KC1','musk':'Musk','bank-marketing':'Bank marketing','eeg-eye-state':'EEG eye state','ozone-level-8hr':'Ozone level, 8 hours','SpeedDating':'Speed dating','churn':'Churn','wilt':'Wilt','telco-customer-churn':'Telecom customer churn','compas-two-years':'COMPAS, two years','seismic-bumps':'Seismic bumps','HMEQ_Data':'Home equity loans','Give-Me-Some-Credit-Sample':'Give Me Some Credit','Support2':'SUPPORT2','Phishing_Legitimate_full':'Phishing or legitimate','Employee':'Employee','in_vehicle_coupon_recommendation':'Vehicle coupon','Marketing_Campaign':'Marketing campaign','polish_companies_bankruptcy':'Polish bankruptcy','Pumpkin_Seeds':'Pumpkin seeds','NATICUSdroid':'NATICUSdroid','cmc':'Contraceptive method','optdigits':'Optical digits','pendigits':'Pen digits','segment':'Image segmentation','satimage':'Satellite image','dna':'DNA','steel-plates-fault':'Steel plates faults'}
def B4():
    X=json.load(open('study/ext/EXT.json'));H=pd.read_csv('results/ext/summary/hygiene.csv').set_index('set');o=[['Dataset','Source','Classes','Rows','Features','Smallest class, %','Bayes error, %','Repeated test rows, %']]
    nm=lambda d:'HR job change' if d['title'].startswith('HR_Analytics') else NX.get(d['title']) or next((v for k,v in NX.items() if d['title'].startswith(k[:20])),d['title'])
    for k,l in(('binary','Natural binary'),('multiclass','Natural multiclass')):
        o.append([f'*{l}*']+['']*7)
        for d in sorted(X[k],key=lambda d:nm(d).lower()):
            h=H.loc[d['name']];o.append([nm(d),f"OpenML {d['did']}" if str(d.get('did') or '').isdigit() else 'UCI '+{'Anuran calls':'406','Gas sensor drift':'224','Gesture phase':'302'}[d['title']],str(d['classes']),f"{d['rows']:,}",str(d['features']),f"{100*round(d['minority']*d['rows'])/d['rows']:.1f}",'–' if h.m!=h.m else f'{100*h.m:.1f}',f'{100*h.dup_test:.1f}'])
    return o
def A1():
    C=json.load(open('analysis/clip.json'));return [['Noise rate','Probability error','Log loss, clipped at 0.01','Log loss, clipped at 0.001','Log loss, clipped at 0.0001']]+[[f'{100*float(k):.0f}%']+[f'{100*v[c]:.1f}' for c in('abs','0.01','0.001','0.0001')] for k,v in C.items()]
def B3():
    s=lambda x:x.split(' > ')[-1];return [['Task','Classes','Rows','Wrong, %','Bayes error, %']]+[[RN[o['name']],(f"{s(o['a'])} / {s(o['b'])}" if o['src']=='allenoise' else f"CIFAR-10N: {CF[o['a']]} / {CF[o['b']]}"),f"{o['rows']:,}",f"{100*o['wrong']:.1f}",f"{100*AR[o['name']]:.1f}"] for o in RJ]
KC=['raw','cl','tuned','caltuned','raw+platt','cl+platt','lwcal','stack','rates','irbl','prop','clean'];KN=['Raw','CL','Tuned','T-cal','R+P','C+P','LWCal','Stack','Rates','IRBL','Ours','True']
def full(q,nm,first='Dataset'):
    o=[[first]+KN]
    for s in sorted(q.index,key=lambda s:nm(s).lower()) if first=='Dataset' else q.index:
        v=q.loc[s,KC];b=v[:-1].min();o.append([nm(s)]+[f'**{x:.3f}**' if k!='clean' and x==b else f'{x:.3f}' for k,x in v.items()])
    o.append(['Mean']+[f'{x:.3f}' for x in q[KC].mean()]);return o
def C4():
    o=[['Pool','Measure','Noise','Threshold, %','Right','Predicted','Observed']]
    for nm,F,A in(('Main study',FR,AF),('Replication',TE,AT)):
        for v,l in(('ll','Log loss'),('ece','Calibration error'),('brier','Brier score')):
            for n in RATE:o.append([nm,l,f'{100*RATE[n]:.0f}%',f'{100*RATE[n]/(1+2*RATE[n]):.1f}']+[str(x) for x in cx(n,v,F,A)])
    return o
def C5():
    o=[['Group','Worse','Change','Accuracy','Wins','Gain']]
    for c,L in(('model',MOD),('noise',NOI)):
        for k,l in L.items():F=FR[FR[c]==k];q=P(F);a=W(q,'raw','cl');b=rivals(q,['stack'])['stack'];o.append([l,str(a[0]),neg(f'{a[2]:+.1f}'),neg(f'{dacc(F):+.2f}'),str(b[0]),f'{b[2]:.1f}'])
    return o
FW=[3.0]+[1.08]*12
TAB=dict(T2=(T2,[1.0,5.2,3.7,3.7,2.4],8.5),T3=(T3,[4.4,1.4,3.2,1.2,1.3,1.4,1.4,1.5,1.2],8.5),T4=(T4,[5.2,1.3,3.7,1.6,1.4,2.8],8),T5=(T5,[8.4,3.8,3.8],9),T6=(T6,[5.2,2.6]+[1.35]*6,8.5),T7=(T7,[8.4,3.8,3.8],9),T8=(T8,[5.6,2.1,1.8,2.3,1.9,2.3],9),
 A1=(A1,[3]*5,8.5),B4=(B4,[2]*8,8),B1=(B1,[4.6,2.7,1.2,1.7,1.7,2.1,2.0],8.5),B2=(B2,[4.8,2.8,1.9,1.9,2.4,2.2],8.5),B3=(B3,[1.2,9.6,1.6,1.7,1.9],8.5),C1=(lambda:full(t,nice),FW,7.5),C2=(lambda:full(T,lambda s:RN[s],'Task'),[1.6]+[1.2]*12,7.5),C3=(lambda:full(u,nice),FW,7.5),C4=(C4,[2.6,3.2,1.6,2.4,1.8,2.2,2.2],9),C5=(C5,[4.6,2.0,2.2,2.4,2.0,2.0],9),C6=(C6,[5.5,1.9,1.7,1.9,1.8,1.6,1.6],8.5))
if __name__=='__main__':
    os.makedirs('analysis/tables',exist_ok=True);clean=lambda c:re.sub(r'\^|\*','',c)
    NO=dict(T2='3',T3='4',T4='5',T5='C10',T6='C8',T7='C9',T8='C11')   # numbers in the paper
    for k,v in TAB.items():
        with open(f'analysis/tables/Table_{NO.get(k,k)}.csv','w',newline='',encoding='utf-8-sig') as f:csv.writer(f,lineterminator='\n').writerows([[clean(c) for c in r] for r in v[0]()])
    print(len(TAB),'tables written')
