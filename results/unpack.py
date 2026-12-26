"""Restore the per-run CSV files from results/archives and check them against results/study/RESULTS_SHA256.txt. Run from the repository root."""
import glob,hashlib,os,tarfile
os.makedirs('logs',exist_ok=True)
for a in sorted(glob.glob('results/archives/*.tar.xz')):
    with tarfile.open(a) as t: t.extractall('results',filter='data'); print(a,sum(m.isfile() for m in t.getmembers()),'files')
bad=n=0
for l in open('results/study/RESULTS_SHA256.txt'):
    h,f=l.split(maxsplit=1); n+=1; bad+=hashlib.sha256(open('results/study/'+f.strip().lstrip('*'),'rb').read()).hexdigest()!=h
print(n,'result files checked,',bad,'differ'); assert not bad
