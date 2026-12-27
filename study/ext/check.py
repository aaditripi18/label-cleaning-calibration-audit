"""Code check on DEV sets only: check.py WHAT KIND"""
import sys; sys.path[:0]=['pilot','study','study/ext']; import ext; from ext import *
warnings.filterwarnings('ignore'); w,k=sys.argv[1:3]; f=[p for p in json.load(open('pilot/SPLIT.json'))['DEV'] if 'german' in p or 'G1489' in p][-1]; t=time.time()
if w=='mc':
    f=[p for p in json.load(open('pilot/SPLIT.json'))['DEV'] if '1497' in p or '41169' in p]
    from sklearn.datasets import make_classification; X,y=make_classification(6000,20,n_informative=8,n_classes=5,n_clusters_per_class=1,flip_y=.1,random_state=0); np.savez('data_ext/_t.npz',X=X,y=y)
    r=mc_cell('T',dict(name='t',path='data_ext/_t.npz'),'sym20',k,0); c=['m','ll','acc','ece','cwece','removed']
else:
    r=dict(em=em_cell,det=det_cell,cost=cost_cell,aud=lambda *a:aud_cell(*a,0),old=lambda *a:locked(*a))[w]('DEV',f,'sym20',k,0); c={'em':['m','ll','auc_u','serr','cv','chosen'],'det':['m','ll','prec','det_auc'],'cost':['m','fits','sec'],'aud':['M','wrong','type','m','ll'],'old':['m','ll','ll4','ll2','ece','ece_ad','slope','icept']}[w]
d=pd.DataFrame(r); print(w,k,round(time.time()-t),'s'); print(d[[x for x in c if x in d]].round(4).to_string(index=False) if w!='aud' else d[d.M>0].pivot_table(index=['type','M','wrong'],columns='m',values='ll').round(4).to_string())
