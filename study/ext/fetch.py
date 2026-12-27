"""Download the extra OpenML tables (natural binary and natural multiclass) with their descriptions. usage: fetch.py"""
import json,os,urllib.request,time,hashlib
from concurrent.futures import ThreadPoolExecutor
BIN=[3,24,38,1053,1067,1116,1461,1471,1487,40536,40701,40983,42178,42192,43551,45562,46431,46468,46860,46868,46925,46935,46937,46940,46950,46951,46969]
MUL=[23,28,32,36,182,40670,40982]
def get(u,n=5):
    for k in range(n):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'dataset-download'}),timeout=120).read()
        except Exception as e:
            if k==n-1: return e
            time.sleep(4*(k+1))
def one(i):
    f=f'data_ext/oml/{i}'
    if not os.path.exists(f+'.json'):
        d=get(f'https://www.openml.org/api/v1/json/data/{i}')
        if isinstance(d,Exception): return i,'desc',str(d)
        open(f+'.json','wb').write(d)
    d=json.load(open(f+'.json',encoding='utf8'))['data_set_description']
    if not os.path.exists(f+'.arff'):
        b=get(d['url'])
        if isinstance(b,Exception): return i,d['name'],str(b)
        open(f+'.arff','wb').write(b)
    b=open(f+'.arff','rb').read(); return i,d['name'],d.get('default_target_attribute'),d.get('ignore_attribute'),d.get('row_id_attribute'),d.get('licence'),d['url'],len(b),'md5 ok' if hashlib.md5(b).hexdigest()==d.get('md5_checksum') else 'md5 differs'
if __name__=='__main__':
    with ThreadPoolExecutor(6) as p:
        for r in p.map(one,BIN+MUL): print(*r,sep=' | ',flush=True)
