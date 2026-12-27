"""Table 6: deletion and repair by type of data. Run results/unpack.py first.
    python analysis/compare.py        prints it and writes analysis/tables/Table_6.csv"""
from tables import *
from effects import eff
ci=lambda e,d=1:neg(f"{e['gain']:.{d}f} [{e['lo']:.{d}f}, {e['hi']:.{d}f}]").replace('−0.0','0.0')
def T6S():
    import ext_tables as x;from ext_results import lx,V;n,h=lx('NATB'),lx('HUMAN');pk=lambda d,a:d[d.set.str.startswith(a)]
    G=[[n,FR[FR.set.isin(x.NAT5)]],[FR[FR.set.isin(x.SPLIT)]],[TE],[pk(RE,'alle')],[pk(RE,'cifar')],[pk(h,'c100')]];K=[]
    for ds in G:
        q=pd.concat([V(d) for d in ds]);e=pd.concat([V(d,'ece') for d in ds]);y=[V(d[d.noise=='none']) for d in ds if (d.noise=='none').any()];K.append((q,e,pd.concat(y) if y else None))
    o=[['Measure','Natural binary','Median split','Replication','AlleNoise','CIFAR-10N','CIFAR-100N'],['Datasets or tasks']+[str(len(q)) for q,_,_ in K],['Target','natural','split','mostly natural','natural','natural','natural'],['Label noise']+['synthetic']*3+['human']*3,['*Deletion*']+['']*6]
    add=lambda l,f:o.append([l]+[f(*k) for k in K]);w=lambda a,b:str(int((a<b).sum()))
    add('Worse log loss, no added noise',lambda q,e,y:'–' if y is None else w(y.raw,y.cl));add('Worse log loss, all settings',lambda q,e,y:w(q.raw,q.cl));add('Median change in log loss, %',lambda q,e,y:neg(f'{100*(q.cl/q.raw-1).median():+.1f}'));add('Worse calibration error',lambda q,e,y:w(e.raw,e.cl))
    o.append(['*Repair better than*']+['']*6)
    for b,l in(('raw','Untouched data'),('cl','Plain deletion'),('tuned','Audit-tuned deletion'),('stack','Stacking on audit'),('irbl','IRBL')):add(l,lambda q,e,y,b=b:w(q.prop,q[b]))
    o.append(['*Gain of the repair, %*']+['']*6)
    for b,l in(('cl','Over plain deletion'),('stack','Over stacking'),('irbl','Over IRBL')):add(l,lambda q,e,y,b=b:ci(eff(q.prop,q[b])))
    return o
if __name__=='__main__':
    os.makedirs('analysis/tables',exist_ok=True);clean=lambda c:re.sub(r'\^|\*','',c);R=T6S();[print(' | '.join(r)) for r in R]
    with open('analysis/tables/Table_6.csv','w',newline='',encoding='utf-8-sig') as f:csv.writer(f,lineterminator='\n').writerows([[clean(c) for c in r] for r in R])
