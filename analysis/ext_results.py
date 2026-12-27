"""Loads the exploratory extension results and prints every group comparison used in Section 5.9 and Appendix D."""
import sys,os,glob,json,pickle; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,pandas as pd; from effects import eff,boot
E_=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results','ext')
os.makedirs(os.path.join(E_,'..','..','logs'),exist_ok=True)
def lx(s):
    F=sorted(glob.glob(os.path.join(E_,s,'*.csv'))); c=os.path.join(E_,'..','..','logs',f'ext_{s}.pkl')
    if os.path.exists(c):
        n,d=pd.read_pickle(c)
        if n==len(F): return d
    if not F: return None
    d=pd.concat([pd.read_csv(f).assign(rep_=f[:-4].split('_')[-1]) for f in F],ignore_index=True); pd.to_pickle((len(F),d),c); return d
V=lambda d,v='ll',i='set':d.pivot_table(index=i,columns='m',values=v)
def show(t,a,B,h=''):
    for b in B:
        if a in t and b in t: q=t[[a,b]].dropna(); e=eff(q[a],q[b]); print(f"  {h}{a} vs {b:11s} n={e['n']} wins {e['wins']} gain {e['gain']:.1f} [{e['lo']:.1f}, {e['hi']:.1f}] HL {e['hl']:.1f} r {e['rb']:.2f} p {e['p']:.1e}")
R10=['raw','cl','tuned','caltuned','raw+platt','cl+platt','lwcal','stack','rates','irbl','no_avg']
def m_ext(): return pd.read_csv(os.path.join(E_,'summary','hygiene.csv')).set_index('set')
if __name__=='__main__':
    W=sys.argv[1:] or ['NATB','CALIB','HUMAN','EM','DET','AUD','HAUD','MC','COST']
    for s in W:
        d=lx(s)
        if d is None: print(s,'no data'); continue
        print(f'\n=== {s}: {d.rep_.size} rows, sets {d.set.nunique()}, models {sorted(d.model.unique())}')
        if s=='NATB':
            t=V(d); print('repair:'); show(t,'prop',R10); H=m_ext().m; w=t.cl>t.raw; print('deletion worse',int(w.sum()),'of',len(t),'median change',round(100*(t.cl/t.raw-1).median(),1)); a=H.reindex(t.index)>=.1; print('m>=.1:',int((w&a).sum()),'of',int(a.sum()),'| corr',round(pd.Series(100*(t.cl/t.raw-1)).corr(H.reindex(t.index),method='spearman'),2))
            z=V(d[d.noise=='none']); print('no noise worse',int((z.cl>z.raw).sum()),'median',round(100*(z.cl/z.raw-1).median(),1),'| repair vs raw no noise',int((z.prop<z.raw).sum()),round(100*(z.prop/z.raw-1).median(),2),round(100*(z.prop/z.raw-1).max(),2))
            for v in('brier','ece'): x=V(d,v); print(v,'deletion worse',int((x.cl>x.raw).sum()),'repair beats raw/cl/stack',[int((x.prop<x[b]).sum()) for b in('raw','cl','stack')])
            for c in('noise','model'): print(c,{k:(int((V(g).cl>V(g).raw).sum()),int((V(g).prop<V(g)['stack']).sum())) for k,g in d.groupby(c)})
        if s=='CALIB':
            for p,g in d.groupby('pool'):
                print(p); x=pd.concat({v:V(g,v).median() for v in('ll','ll4','ll2','ece','ece_ad','slope','icept')},axis=1); print(x.round(3).to_string())
                for v in('ll4','ll','ll2','ece','ece_ad'): t=V(g,v); print(' ',v,'deletion worse',int((t.cl>t.raw).sum()),'of',len(t),f'{100*(t.cl/t.raw-1).median():+.1f}%','| repair better than',{b:int((t.prop<t[b]).sum()) for b in('raw','cl','stack','irbl','no_avg')})
        if s=='HUMAN':
            d['ver']=np.where(d.set.str.startswith('c100'),'c100',d.set.str.split('_').str[-1])
            for k,g in d.groupby('ver'): t=V(g); print(k,len(t),'noise',round(g.noise_rate.mean(),3),'deletion worse',int((t.cl>t.raw).sum()),f'{100*(t.cl/t.raw-1).median():+.1f}%','repair better',{b:int((t.prop<t[b]).sum()) for b in R10})
        if s=='EM':
            for p,g in d.groupby(np.where(d.set.str.startswith('alle'),'AlleNoise',np.where(d.set.str.startswith('cifar'),'CIFAR-10N',np.where(d.pool=='HUMAN','CIFAR-100N',d.pool)))):
                t=V(g); print(p,'mean ll',t.mean().round(4).to_dict()); show(t,'irbl',[c for c in t if c!='irbl']); show(t,'na_feat',['na_base','na_chosen']); print(' auc_u',V(g,'auc_u').mean().round(3).to_dict(),'serr',V(g,'serr').mean().round(3).to_dict(),'learned',g.learned.mean().round(3),'skew',g['skew'].mean().round(3),'flag_prec',g.flag_prec.mean().round(3),'chosen',g[g.m=='na_chosen'].chosen.value_counts().to_dict())
        if s=='DET':
            for p,g in d.groupby('pool'):
                t=V(g); print(p,len(t)); print(pd.concat({v:V(g,v).mean() for v in('ll','ece','acc','prec','false_rm','det_auc')},axis=1).round(4).to_string()); print('  deletion worse than untouched',{c:int((t[c]>t.raw).sum()) for c in t if c!='raw' and 'prop' not in c}); show(t,'prop_cl',[c for c in t if c!='prop_cl'])
        if s=='AUD':
            for (ty,w),g in d[d.M>0].groupby(['type','wrong']):
                for M,h in g.groupby('M'):
                    t=V(h).join(V(d[d.M==0])); print(ty,w,M,'mean ll',t.mean().round(4).to_dict(),'| repair wins',{b:int((t.prop<t[b]).sum()) for b in t if b!='prop'},'| sd over draws',round(h[h.m=='prop'].groupby(['set','model','seed']).ll.std().mean(),4))
        if s=='HAUD':
            for w,g in d.groupby('auditor'): t=V(g); print(w,'audit error',g.audit_err.mean().round(3),'flagged',g.audit_err_flagged.mean().round(3),'shared',g.audit_err_shared.mean().round(3),t.mean().round(4).to_dict(),'repair wins',{b:int((t.prop<t[b]).sum()) for b in t if b!='prop'})
        if s=='MC':
            d['src']=np.where(d.noise=='human',d.set,'tabular')
            for k,g in d.groupby('src'):
                t=V(g); print(k,len(t)); print(pd.concat({v:V(g,v).mean() for v in('ll','brier','ece','cwece','acc')},axis=1).round(4).to_string()); show(t,'prop',[c for c in t if c not in('prop','clean')]) if len(t)>4 else None
                if k=='tabular': print('  deletion worse by noise',{n:int((V(h).cl>V(h).raw).sum()) for n,h in g.groupby('noise')},'overall',int((t.cl>t.raw).sum()))
        if s=='COST': print(d.pivot_table(index='m',columns='model',values='sec').join(d.groupby('m').fits.first()).round(1).to_string())
