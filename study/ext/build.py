"""Turn the downloaded OpenML files into X, y tables (same encoding as the main study: categories become sorted codes, missing values are left for the loader).
Dropped: identifiers, columns the source marks as ignored, and columns recorded after the outcome. Writes data_ext/npz and study/ext/EXT.json."""
import json,re,csv,glob,os,hashlib,numpy as np
DROP={1116:['ID','molecule_name','conformation_name'],40536:['decision','decision_o'],42178:['customerID'],43551:['emp_id'],46860:['hospdead','sfdm2','d_time','d.time','slos','surv2m','surv6m','prg2m','prg6m','dnr','dnrday','totcst','totmcst','charges','avtisst','id','rownames'],46868:['id'],46935:['enrollee_id'],46940:['ID']}
def read(i):
    L=open(f'data_ext/oml/{i}.arff',encoding='utf8',errors='replace').read().splitlines(); names=[];nom=[]
    for k,l in enumerate(L):
        q=l.strip()
        if q.lower().startswith('@attribute'):
            m=re.match(r"@attribute\s+('(?:[^'\\]|\\.)*'|\"[^\"]*\"|\S+)\s+(.*)",q,re.I); names.append(m[1].strip('\'"')); z=m[2].strip().lower(); nom.append(z[0]=='{' or z.startswith(('string','date')))
        elif q.lower().startswith('@data'): s=k+1; break
    D=[l for l in L[s:] if l.strip() and l[0]!='%']; qc="'" if sum("'" in l for l in D[:200])>sum('"' in l for l in D[:200]) else '"'
    W=[x for x in csv.reader(D,quotechar=qc,escapechar='\\',skipinitialspace=True)]; ok=[x for x in W if len(x)==len(names)]
    return names,nom,ok,len(W)-len(ok)
def table(i,show=False):
    d=json.load(open(f'data_ext/oml/{i}.json',encoding='utf8'))['data_set_description']; names,nom,W,bad=read(i); t=names.index(d['default_target_attribute']); dr={a.lower() for a in DROP.get(i,[])}
    keep=[j for j,n in enumerate(names) if j!=t and n.lower() not in dr]; info=[]
    def col(j):
        v=[x[j].strip() for x in W]
        w=[a for a in v if a not in('','?')]; text=np.mean([re.fullmatch(r'-?\d+(\.\d+)?',a) is None for a in w])>.05
        if nom[j] and (text or len(set(w))<=60): u={a:b for b,a in enumerate(sorted(set(v)-{'?',''}))}; info.append((names[j],len(u))); return np.array([u.get(a,np.nan) for a in v],float)
        return np.array([np.nan if a in('?','') else float(a) if re.match(r'-?[\d.]',a) else np.nan for a in v])
    y=np.array([x[t].strip() for x in W]); X=np.c_[tuple(col(j) for j in keep)]; ok=y!='?'; X,y=X[ok],y[ok]; X=X[:,np.nan_to_num(np.nanstd(X,0))>0]      # missing values stay missing here; the loader fills them with the median of the training rows
    if show: print(i,d['name'],X.shape,'bad',bad,dict(zip(*np.unique(y,return_counts=True))) ,'| high-cardinality',[a for a in info if a[1]>60],'|',' '.join(names)[:420])
    return d,X.astype('f4'),np.unique(y,return_inverse=True)[1]
if __name__=='__main__':
    import sys; sys.path.insert(0,'study/ext'); from fetch import BIN,MUL; out=dict(binary=[],multiclass=[])
    for g,I in(('binary',BIN),('multiclass',MUL)):
        for i in I:
            d,X,y=table(i,'-v' in sys.argv); f=f'data_ext/npz/{"N" if g=="binary" else "K"}{i}.npz'; np.savez_compressed(f,X=X,y=y)
            c=np.bincount(y)
            if g=='binary' and c.min()/len(y)<.03: print('left out, smaller class under 3%:',d['name']); os.remove(f); continue
            out[g].append(dict(name=os.path.basename(f)[:-4],path=f,title=d['name'],did=i,url=d['url'],licence=d.get('licence'),rows=len(y),features=X.shape[1],missing=round(float(np.isnan(X).mean()),4),classes=len(c),minority=round(c.min()/len(y),4)))
    R='C:/Projects/q1-paper5-phase1/data_raw/'
    for n,t in(('npz_anuran','Anuran calls'),('npz_gasdrift','Gas sensor drift'),('npz_gesture','Gesture phase')):
        z=np.load(R+n+'.npz',allow_pickle=True); c=np.unique(z['y'],return_counts=True)[1]; out['multiclass'].append(dict(name=n,path=R+n+'.npz',title=t,rows=len(z['y']),features=z['X'].shape[1],classes=len(c),minority=round(c.min()/len(z['y']),4)))
    json.dump(out,open('study/ext/EXT.json','w'),indent=1); print({k:len(v) for k,v in out.items()})
