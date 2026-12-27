"""New figures from the exploratory extensions: Figure_D1 (audit size and quality), Figure_5 (reliability). Same style as figures.py."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from ext_results import *; from results import FR,AF,LAB,MOD,NOI
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial'],'font.size':9,'axes.labelsize':9.5,'axes.titlesize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42,'svg.fonttype':'none'})
BL,OR,GN,VM,GY='#0072B2','#E69F00','#009E73','#D55E00','#7F7F7F';WD=6.3;OUT=os.environ.get('FIGOUT',os.path.join(os.path.dirname(os.path.abspath(__file__)),'figures'))
ST=dict(raw=(GY,'v','Untouched data'),cl=(VM,'o','Deletion'),tuned=(OR,'s','Audit-tuned deletion'),stack=(GN,'^','Stacking on audit'),prop=(BL,'D','Repair (proposed)'))
os.makedirs(OUT,exist_ok=True)
def fig(f,n):
    for e in('pdf','svg','png'):f.savefig(os.path.join(OUT,f'{n}.{e}'),dpi=600,metadata=dict(pdf={'Creator':None,'Producer':None,'CreationDate':None},svg={'Creator':None,'Date':None},png={'Software':None})[e])
    plt.close(f)
def rel(d):
    "pooled reliability: bins of width 1/15, every dataset with the same total weight"
    S=np.zeros((15,3))
    for _,g in d.groupby('set'):
        x=np.sum([np.array(json.loads(b)) for b in g.bins],0);S+=x/x[:,0].sum()
    k=S[:,0]>.002;return S[k,1]/S[k,0],S[k,2]/S[k,0]
def f7():
    d=lx('CALIB');f,a=plt.subplots(1,3,figsize=(WD,2.75),sharey=True,layout='constrained')
    for x,g,t in zip(a,(d[(d.pool=='FRESH')&(d.noise=='none')],d[(d.pool=='FRESH')&(d.noise=='sym20')],d[d.pool=='REAL']),('(a) No added noise','(b) Symmetric 20%','(c) Real label errors')):
        x.plot([0,1],[0,1],color='k',lw=.8,ls='--')
        for m in('raw','cl','stack','prop'):c,mk,l=ST[m];p,q=rel(g[g.m==m]);x.plot(p,q,color=c,marker=mk,ms=3.8,lw=1.2,label=l,clip_on=False)
        x.set_title(t,loc='left');x.set_xlabel('Predicted probability');x.set_xlim(0,1);x.set_ylim(0,1);x.set_xticks([0,.5,1],['0','0.5','1']);x.set_aspect('equal')
    a[0].set_ylabel('Observed frequency');h,l=a[0].get_legend_handles_labels();f.legend(h,l,ncol=4,loc='outside upper center',frameon=False,columnspacing=1.2,handletextpad=.4);fig(f,'Figure_5')
def f8():
    d=lx('AUD');b=V(d[d.M==0]).raw;f,a=plt.subplots(1,3,figsize=(WD,2.95),sharey=True,layout='constrained')
    def line(x,g,X,key):
        for m in('cl','tuned','stack','prop'):
            c,mk,l=ST[m];Y=[]
            for k in X:q=(V(d[d.M==0]).cl if m=='cl' else V(g[g[key]==k])[m]);r=100*(q/b.reindex(q.index)-1);Y.append((r.median(),*boot(r)))
            Y=np.array(Y);i=np.arange(len(X));x.plot(i,Y[:,0],color=c,marker=mk,ms=4.2,lw=1.3,label=l);(x.fill_between(i,Y[:,1],Y[:,2],color=c,alpha=.15,lw=0) if m=='prop' else None)
        x.axhline(0,color='k',lw=.7,ls='--');x.set_xticks(range(len(X)),[f'{100*k:g}' if key=='wrong' else str(k) for k in X])
    M=[25,50,100,150,200,400,800];w=[0,.01,.025,.05,.1,.15];line(a[0],d[(d.type=='none')],M,'M');a[0].tick_params(axis='x',labelsize=8);z=d[(d.type=='none')&(d.M==200)]
    for x,t in((a[1],'random'),(a[2],'unsure')):line(x,pd.concat([z,d[d.type==t]]),w,'wrong');x.set_xlabel('Wrong audit answers (%)');x.tick_params(axis='x',labelsize=8)
    a[0].set_xlabel('Labels checked');a[0].set_ylabel('Log loss against untouched data (%)');[x.set_title(t,loc='left') for x,t in zip(a,('(a) Audit size','(b) Random mistakes','(c) Mistakes where unsure'))]
    h,l=a[0].get_legend_handles_labels();f.legend(h,l,ncol=4,loc='outside upper center',frameon=False,columnspacing=1.2,handletextpad=.4);fig(f,'Figure_D1')
if __name__=='__main__': [globals()[k]() for k in(sys.argv[1:] or ['f7','f8'])];print('ok')
