"""Download and build the data of the exploratory extensions: 33 OpenML tables, three UCI tables, CIFAR-100 and the CIFAR-100N labels (about 0.4 GB).

    python data/get_ext.py                 download, build, check        (then: python study/ext/cifar100_features.py)
    python data/get_ext.py --build-only    use source files that are already in the folder

Run data/get_real.py and study/cifar_features.py first. CIFAR-100N labels are CC BY-NC 4.0. Nothing is copied here."""
import hashlib,json,os,sys,numpy as np,pandas as pd; sys.path.insert(0,'data'); import get_tables as G; from get_tables import R,Z,enc,fetch
UCI={'406':'anuran+calls+mfccs','224':'gas+sensor+array+drift+dataset','302':'gesture+phase+segmentation'}
IMG={'data_real/cifar100/cifar-100-python.tar.gz':'https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz','data_real/cifar100n/CIFAR-100_human.pt':'https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/main/data/CIFAR-100_human.pt'}
def anuran(): d=pd.read_csv(Z(406).open('Frogs_MFCCs.csv')); r=d.groupby('Species').RecordID.nunique(); d=d[d.Species.isin(r.index[r>=3])]; return d.iloc[:,:22].values.astype(float),enc(d.Species)
def gasdrift():
    L=[l.split() for b in range(1,11) for l in Z(224).read(f'Dataset/batch{b}.dat').decode().splitlines()]; return np.array([[float(v.split(':')[1]) for v in p[1:]] for p in L]),np.array([int(float(p[0].split(';')[0]))-1 for p in L])
def gesture():
    D=[pd.read_csv(Z(302).open(f'{v}_va3.csv')) for v in('a1','a2','a3','b1','b3','c1','c3')]; m={'D':'Rest','P':'Preparation','S':'Stroke','H':'Hold','R':'Retraction'}
    return np.vstack([d.iloc[:,:32].values.astype(float) for d in D]),enc(np.concatenate([d.iloc[:,-1].astype(str).str.strip().replace(m).values for d in D]))
if __name__=='__main__':
    sha=lambda f:hashlib.sha256(open(f,'rb').read()).hexdigest(); H={l.split()[1].lstrip('*'):l.split()[0] for l in open('study/ext/DATA_SHA256.txt') if l.strip()}
    for a in('data_ext/oml','data_ext/npz',R): os.makedirs(a,exist_ok=True)
    if '--build-only' not in sys.argv:
        for i,n in UCI.items(): fetch(f'https://archive.ics.uci.edu/static/public/{i}/{n}.zip',f'{R}/uci/{i}.zip')
        for f,u in IMG.items(): fetch(u,f)
        assert not os.system(f'"{sys.executable}" study/ext/fetch.py')
    for f in H: p=f if '/' in f else 'data_ext/oml/'+f; print(f,('hash matches' if sha(p)==H[f] else 'HASH DIFFERS') if os.path.exists(p) else 'not present')
    for f in(anuran,gasdrift,gesture): X,y=f(); q=f'{R}/npz_{f.__name__}.npz'; os.path.exists(q) or np.savez(q,X=X,y=y); print(f.__name__,X.shape,G.digest(X,y))
    a=open('study/ext/EXT.json','rb').read(); assert not os.system(f'"{sys.executable}" study/ext/build.py'); same=json.load(open('study/ext/EXT.json'))==json.loads(a); open('study/ext/EXT.json','wb').write(a); print('dataset list','same as in the study' if same else 'DIFFERS from the study')
