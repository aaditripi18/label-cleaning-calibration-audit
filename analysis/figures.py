"""Figures at 16 cm width, Arial 9 to 10 pt, Okabe-Ito colours. Vector PDF and SVG, 600 dpi PNG."""
from results import *
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt;from matplotlib.patches import FancyBboxPatch;from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial'],'mathtext.fontset':'custom','mathtext.rm':'Arial','mathtext.it':'Arial:italic','mathtext.bf':'Arial:bold','font.size':9,'axes.labelsize':9.5,'axes.titlesize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42,'svg.fonttype':'none'})
BL,OR,GN,VM,GY,SK,PU='#0072B2','#E69F00','#009E73','#D55E00','#7F7F7F','#56B4E9','#CC79A7';WD=6.3
def fig(f,n):
    for e in('pdf','svg','png'):f.savefig(os.path.join(H,'figures',f'{n}.{e}'),dpi=600,metadata=dict(pdf={'Creator':None,'Producer':None,'CreationDate':None},svg={'Creator':None,'Date':None},png={'Software':None})[e])
    plt.close(f)
os.makedirs(os.path.join(H,'figures'),exist_ok=True)
# 1 theory
f,a=plt.subplots(1,2,figsize=(WD,3.0),layout='constrained');x=np.linspace(0,1,1001);a[0].plot([0,1],[0,1],color='k',lw=.9,ls='--');a[0].plot(x,.2+.6*x,color=GY,lw=2);a[0].plot([0,.5],[0,0],color=VM,lw=2);a[0].plot([.5,1],[1,1],color=VM,lw=2)
a[0].text(.27,.44,'left alone',color='#555555',rotation=0,ha='center');a[0].text(.25,.06,'after deletion',color=VM,ha='center');a[0].text(.75,.92,'after deletion',color=VM,ha='center');a[0].text(.60,.40,'true probability',color='k',ha='left');a[0].annotate('',(.47,.46),(.595,.42),arrowprops=dict(arrowstyle='-',lw=.6));a[0].set_xlabel('True probability $\\eta(x)$');a[0].set_ylabel('Predicted probability');a[0].set_title('(a) 20% symmetric label noise',loc='left');a[0].set_xlim(0,1);a[0].set_ylim(-.02,1.02)
m=np.linspace(0,.5,501);a[1].plot(m,m,color=VM,lw=2);a[1].text(.355,.375,'after deletion',color=VM,ha='right')
for r,c,ls in((.1,SK,'-'),(.2,BL,'--'),(.4,'k',':')):
    a[1].plot(m,r*(1-2*m),color=c,lw=1.8,ls=ls);k=r/(1+2*r);a[1].scatter([k],[k],s=30,color=c,zorder=5,lw=0);a[1].text(k+(.036 if r<.4 else .022),k+(.012 if r<.4 else .004),f'{100*k:.1f}%',color='k',va='center',ha='left',zorder=4);a[1].text(.006,r+.012,f'left alone, $r$ = {100*r:.0f}%',color=c) if r==.4 else a[1].text(.012,r+.006,f'$r$ = {100*r:.0f}%',color='k')
a[1].set_xlabel('Ambiguity $m(x)$');a[1].set_ylabel('Probability error');a[1].set_title('(b) Where the two errors cross',loc='left');a[1].set_xlim(0,.5);a[1].set_ylim(0,.5);fig(f,'Figure_1')
# 2 method
f=plt.figure(figsize=(WD,2.55));x=f.add_axes([0,0,1,1]);x.set_xlim(0,630);x.set_ylim(0,255);x.axis('off')
B=[('1. Flag','out-of-fold\nprobabilities;\nconfident\nlearning'),('2. Audit','check 200 labels:\n100 flagged,\n100 not flagged,\nwith weights'),('3. Error model','chance that each\nlabel is wrong'),('4. Correct','turn labels into\nfractions and\nrefit'),('5. Calibrate','average with\nuntouched model;\nbeta map')];w=112;g=15.5
for i,(t,b) in enumerate(B):
    l=4+i*(w+g);on=i==1;x.add_patch(FancyBboxPatch((l,88),w,158,boxstyle='round,pad=0,rounding_size=7',fc='#E3F1FA' if on else '#F5F5F5',ec=BL if on else '#555555',lw=1.5 if on else 1));x.text(l+w/2,224,t,ha='center',va='center',fontsize=10,weight='bold',color=BL if on else 'k');x.text(l+w/2,155,b,ha='center',va='center',fontsize=9,linespacing=1.45)
    if i:x.annotate('',(l-1,167),(l-g+1,167),arrowprops=dict(arrowstyle='-|>',color='k',lw=1,shrinkA=0,shrinkB=0,mutation_scale=9))
c3,c4=4+2*(w+g)+w/2,4+3*(w+g)+w/2;x.plot([c4,c4,c3],[88,50,50],color='k',lw=1);x.annotate('',(c3,87),(c3,50),arrowprops=dict(arrowstyle='-|>',color='k',lw=1,shrinkA=0,shrinkB=0,mutation_scale=9));x.text((c3+c4)/2,33,'repeat once with the refitted model',ha='center',va='center',fontsize=9);x.text(4+w+g+w/2,60,'the only step that\nneeds a person',ha='center',va='center',fontsize=9,color=BL);fig(f,'Figure_2')
# 3 harm
pc=lambda t:100*(t.cl/t.raw-1);z=P(FR[FR.noise=='none']);t=P(FR);e=P(FR,'ece');fr=FR[FR.m=='cl'].groupby('set').false_rm.mean();T=P(RE)
f,a=plt.subplots(2,2,figsize=(WD,5.4),layout='constrained');a=a.ravel()
def sc(x,u,v,c,mk='o',l=None):x.scatter(u,v,s=24,color=c,marker=mk,lw=0,label=l,zorder=3,alpha=.9)
for x,y,tt in((a[0],pc(z),'(a) No added noise'),(a[1],pc(t),'(b) All six noise settings')):
    q=y>0;A=100*AF.reindex(y.index);sc(x,A[q],y[q],VM,'o',f'worse ({q.sum()})');sc(x,A[~q],y[~q],BL,'^',f'better ({(~q).sum()})') if (~q).any() else 0;x.set_title(tt,loc='left');x.set_xlabel('Estimated Bayes error (%)');x.set_ylabel('Log loss change after deletion (%)');x.legend(frameon=False,loc='lower right',handletextpad=.1)
y=pc(T);A=100*AR.reindex(y.index);k=y.index.str.startswith('alle');sc(a[2],A[k],y[k],VM,'o','AlleNoise (25)');sc(a[2],A[~k],y[~k],BL,'^','CIFAR-10N (5)');a[2].legend(frameon=False,loc='lower right',handletextpad=.1);a[2].set_title('(c) Real label errors',loc='left');a[2].set_xlabel('Estimated Bayes error (%)');a[2].set_ylabel('Log loss change after deletion (%)')
sc(a[3],100*fr.reindex(e.index),100*(e.cl-e.raw),GN);a[3].set_title('(d) Calibration against wrong deletions',loc='left');a[3].set_xlabel('Correct rows deleted (% of all rows)');a[3].set_ylabel('Change in calibration error (points)')
for x in a:x.axhline(0,color='k',lw=.7,ls='--',zorder=1)
fig(f,'Figure_3')
# 4 learner by noise
f,a=plt.subplots(1,2,figsize=(WD,2.75),layout='constrained',sharey=True);cm=LinearSegmentedColormap.from_list('b',[BL,'#FFFFFF',VM])
for x,F,tt in zip(a,(FR,TE),('(a) Main study','(b) Replication')):
    g=F.pivot_table(index=['model','noise','set'],columns='m',values='ll');M=(g.cl>g.raw).groupby(level=[0,1]).sum().unstack().loc[list(MOD),list(NOI)];x.imshow(M,cmap=cm,vmin=0,vmax=36,aspect='auto');x.set_xticks(range(6),['None','Sym.\n10%','Sym.\n20%','Sym.\n40%','Un-\neven','Bound-\nary']);x.set_yticks(range(5),list(MOD.values()));x.set_title(tt,loc='left');[s.set_visible(False) for s in x.spines.values()];x.tick_params(length=0)
    [x.text(j,i,str(M.iloc[i,j]),ha='center',va='center',color='k',fontsize=9) for i in range(5) for j in range(6)]
fig(f,'Figure_4')
# 5 per set
o=AF.sort_values().index;f,a=plt.subplots(1,2,figsize=(WD,7.3),sharey=True,layout='constrained',width_ratios=[1.25,1]);yy=np.arange(36)[::-1];nm=lambda s:N[s] if s in N else D['openml'][s]['name']
SH={'G4548':'Buzz, Tom’s Hardware','G43751':'Solar radiation','G43752':'Campus gym','F44143':'NYC green taxi','F44963':'Protein tertiary structure','F42571':'Allstate claims','F44993':'Health insurance','F44983':'Miami housing','F44992':'FPS benchmark','F44975':'Wave energy','F42731':'House sales','G43927':'Avocado sales','F42225':'Diamonds','F537':'Houses','F574':'House 16H','G198':'Delta elevators','G23515':'Sulfur','G503':'Wind','G44026':'FIFA','npz_asp':'ASP-POTASSCO'}
nm=lambda s,g=nm:SH.get(s) or g(s)
for m,c,mk in(('cl',VM,'o'),('tuned',OR,'s'),('stack',GN,'^'),('prop',BL,'D')):
    v=100*(t[m]/t.raw-1).reindex(o);a[0].scatter(v,yy,s=18,color=c,marker=mk,lw=0,label={'cl':'Deletion','tuned':'Audit-tuned deletion','stack':'Stacking on audit','prop':'Repair (proposed)'}[m],zorder=3)
v=100*(1-t.prop/t['stack']).reindex(o);a[1].barh(yy,v,color=np.where(v>0,BL,VM),height=.62)
a[0].axvline(0,color='k',lw=.7,ls='--');a[1].axvline(0,color='k',lw=.7);a[0].set_yticks(yy,[f'{nm(s)} ({100*AF[s]:.0f}%)' for s in o]);a[0].set_xlabel('Log loss against untouched data (%)');a[1].set_xlabel('Gain over stacking (%)');a[0].set_ylim(-.7,35.7);[x.axhline(q,lw=.4,color='#DDDDDD',zorder=0) for x in a for q in yy]
h,l=a[0].get_legend_handles_labels();f.legend(h,l,ncol=4,loc='outside upper center',frameon=False,handletextpad=.2,columnspacing=1.4);fig(f,'Figure_6')
# 6 sweeps
f,a=plt.subplots(1,2,figsize=(WD,2.95),sharey=True,layout='constrained');S=SW[(SW.noise=='sym20')]
for m,c,mk,l in(('raw',GY,'v','Untouched data'),('cl',VM,'o','Deletion'),('tuned',OR,'s','Audit-tuned deletion'),('stack',GN,'^','Stacking on audit'),('prop',BL,'D','Repair (proposed)')):
    q=S[(S.wrong==0)&(S.m==m)].groupby('ask').ll.mean();a[0].plot(range(5),q.values,color=c,marker=mk,ms=5,lw=1.4,label=l);q=S[(S.ask==200)&(S.m==m)].groupby('wrong').ll.mean();a[1].plot(100*q.index,q.values,color=c,marker=mk,ms=5,lw=1.4)
a[0].set_xticks(range(5),q0:=['50','100','200','400','800']);a[0].set_xlabel('Labels checked in the audit');a[0].set_ylabel('Mean log loss');a[1].set_xticks([0,5,10]);a[1].set_xlabel('Audit answers that are wrong (%)');a[0].set_title('(a) Audit size',loc='left');a[1].set_title('(b) Audit quality, 200 labels',loc='left');h,l=a[0].get_legend_handles_labels();f.legend(h,l,ncol=3,loc='outside upper center',frameon=False,columnspacing=1.4);fig(f,'Figure_C1');print('ok')
