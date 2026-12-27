"""ResNet-18 features of the 50,000 CIFAR-100 training images, with the network and preprocessing of the locked CIFAR-10 script. usage: cifar100_features.py [N]"""
import sys,tarfile; src=open('study/cifar_features.py').read().split('X=[];Y=[]')[0]; exec(src)
sys.path[:0]=['pilot','study','study/ext']; from ext import human
with tarfile.open('data_real/cifar100/cifar-100-python.tar.gz') as t: d=U(t.extractfile('cifar-100-python/train'),encoding='bytes').load()
X=d[b'data'].reshape(-1,3,32,32); c,n=human('c100'); assert (np.array(d[b'coarse_labels'])==c).all(); print('label order matches the images',len(c),'| wrong coarse labels',round((n['coarse']!=c).mean(),4),flush=True)
torch.set_num_threads(6); m=R(); m.load_state_dict(torch.load('data_real/resnet18/resnet18-f37072fd.pth',weights_only=True)); m.eval(); mu=torch.tensor([.485,.456,.406])[:,None,None]; sd=torch.tensor([.229,.224,.225])[:,None,None]; out=[]; t=time.time(); N=int(sys.argv[1]) if len(sys.argv)>1 else len(X)
with torch.inference_mode():
    for i in range(0,N,128): x=torch.nn.functional.interpolate(torch.from_numpy(X[i:min(i+128,N)]).float()/255,size=224,mode='bilinear',align_corners=False); out.append(m((x-mu)/sd).numpy())
print('images/s',round(N/(time.time()-t),1),flush=True)
if N==len(X): np.savez_compressed('data_real/cifar100/features.npz',X=np.concatenate(out).astype(np.float32)); print('saved',flush=True)
