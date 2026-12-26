"""Download the data with real annotation errors (AlleNoise, CIFAR-10N, CIFAR-10, ResNet-18 weights; about 250 MB) and check the hashes.
    python data/get_real.py      then      python study/cifar_features.py      (image features, needs PyTorch)
CIFAR-10N labels are CC BY-NC 4.0 and AlleNoise is MIT. The files are fetched from their authors and are not copied here."""
import hashlib,json,os,sys; sys.path.insert(0,'data'); from get_tables import fetch
H={l.split()[1].lstrip('*'):l.split()[0] for l in open('data_real/SHA256SUMS.txt') if l.strip()}; bad=0
for f,u in json.load(open('data/sources.json',encoding='utf8'))['real'].items():
    fetch(u,'data_real/'+f); ok=hashlib.sha256(open('data_real/'+f,'rb').read()).hexdigest()==H['data_real/'+f]; bad+=not ok; print(f,'hash matches' if ok else 'HASH DIFFERS',flush=True)
sys.exit(bool(bad))
