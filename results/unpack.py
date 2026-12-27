"""Restore the per-run CSV files from results/archives and results/ext/archives, and check them against the hash lists. Run from the repository root."""
import glob,hashlib,os,tarfile
os.makedirs('logs',exist_ok=True); bad=n=0
for src,to,base in(('results/archives','results','results/study'),('results/ext/archives','results/ext','results/ext')):
    for a in sorted(glob.glob(src+'/*.tar.xz')):
        with tarfile.open(a) as t: t.extractall(to,filter='data'); print(a,sum(m.isfile() for m in t.getmembers()),'files')
    for l in open(base+'/RESULTS_SHA256.txt'):
        h,f=l.split(maxsplit=1); n+=1; bad+=hashlib.sha256(open(base+'/'+f.strip().lstrip('*'),'rb').read()).hexdigest()!=h
print(n,'result files checked,',bad,'differ'); assert not bad
