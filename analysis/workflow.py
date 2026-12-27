"""Figure_7: workflow for practice. Same style as figures.py."""
import os,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt;from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial'],'pdf.fonttype':42,'svg.fonttype':'none'})
OUT=os.environ.get('FIGOUT',os.path.join(os.path.dirname(os.path.abspath(__file__)),'figures'));BL,VM,GN='#0072B2','#D55E00','#009E73'
os.makedirs(OUT,exist_ok=True);f=plt.figure(figsize=(6.3,5.1));x=f.add_axes([0,0,1,1]);x.set_xlim(0,630);x.set_ylim(0,510);x.axis('off')
def bx(l,b,w,h,t,fc='#F5F5F5',ec='#555555',bold=None):
    x.add_patch(FancyBboxPatch((l,b),w,h,boxstyle='round,pad=0,rounding_size=7',fc=fc,ec=ec,lw=1.2))
    if bold:x.text(l+w/2,b+h-17,bold,ha='center',va='center',fontsize=9.5,weight='bold');x.text(l+w/2,b+(h-22)/2,t,ha='center',va='center',fontsize=9,linespacing=1.35)
    else:x.text(l+w/2,b+h/2,t,ha='center',va='center',fontsize=9.5,linespacing=1.35)
def ar(a,b,t=None,at=None):
    x.annotate('',b,a,arrowprops=dict(arrowstyle='-|>',color='k',lw=1,shrinkA=0,shrinkB=0,mutation_scale=9))
    if t:x.text(*at,t,ha='left',va='center',fontsize=9)
Q='#FFFFFF';A='#E3F1FA';L,Wq=20,270;R,Wa=350,265
bx(L,446,Wq,50,'More than two classes?',Q);bx(R,440,Wa,62,'200 checked labels',A,BL,'Stacking on the audit')
bx(L,352,Wq,62,'100 flagged and 100 other labels;\nnote how many flagged labels are wrong',A,BL,'Audit 200 labels')
bx(L,264,Wq,62,'Could the errors follow a pattern\n(sellers, coders, rules)?',Q);bx(R,256,Wa,78,'audit-chosen error model, no averaging;\nIRBL is an alternative',A,BL,'Refined repair')
bx(L,182,Wq,50,'Are most flagged labels correct?',Q);bx(R,176,Wa,62,'do not delete; the repair is optional',A,BL,'Keep the rows')
bx(L,88,Wq,62,'Do the classes overlap\n(Bayes error 0.10 or more)?',Q);bx(R,88,Wa,62,'do not delete',A,BL,'Repair')
bx(L,4,Wq,54,'deletion is the fallback',A,BL,'Repair')
for a,b in((446,414),(352,326),(264,232),(182,150),(88,58)):ar((L+Wq/2,a),(L+Wq/2,b+1))
for y in(471,295,207,119):ar((L+Wq,y),(R-1,y),'yes',(L+Wq+22,y+10))
for y in(430,248,166,73):x.text(L+Wq/2+7,y,'no',fontsize=9,va='center')
for e in('pdf','svg','png'):f.savefig(os.path.join(OUT,f'Figure_7.{e}'),dpi=600,metadata=dict(pdf={'Creator':None,'Producer':None,'CreationDate':None},svg={'Creator':None,'Date':None},png={'Software':None})[e])
