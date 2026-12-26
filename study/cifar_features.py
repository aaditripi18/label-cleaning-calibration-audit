"""ResNet-18 (ImageNet weights) penultimate features of the 50,000 CIFAR-10 training images, in the file order of the archive (the order CIFAR-10N labels use)."""
import tarfile,pickle,numpy as np,torch,sys,time
from torch import nn
class B(nn.Module):
    def __init__(s,i,o,t):
        super().__init__(); s.conv1=nn.Conv2d(i,o,3,t,1,bias=False); s.bn1=nn.BatchNorm2d(o); s.conv2=nn.Conv2d(o,o,3,1,1,bias=False); s.bn2=nn.BatchNorm2d(o); s.downsample=nn.Sequential(nn.Conv2d(i,o,1,t,bias=False),nn.BatchNorm2d(o)) if t>1 else None
    def forward(s,x): y=s.bn2(s.conv2(torch.relu(s.bn1(s.conv1(x))))); return torch.relu(y+(s.downsample(x) if s.downsample else x))
class R(nn.Module):
    def __init__(s):
        super().__init__(); s.conv1=nn.Conv2d(3,64,7,2,3,bias=False); s.bn1=nn.BatchNorm2d(64); s.pool=nn.MaxPool2d(3,2,1); L=lambda i,o,t:nn.Sequential(B(i,o,t),B(o,o,1)); s.layer1=L(64,64,1); s.layer2=L(64,128,2); s.layer3=L(128,256,2); s.layer4=L(256,512,2); s.fc=nn.Linear(512,1000)
    def forward(s,x): return s.layer4(s.layer3(s.layer2(s.layer1(s.pool(torch.relu(s.bn1(s.conv1(x)))))))).mean((2,3))
class U(pickle.Unpickler):                       # the archive holds plain arrays and lists only
    def find_class(s,m,n):
        if m.startswith('numpy') and n in('_reconstruct','ndarray','dtype'): return super().find_class('numpy._core.multiarray' if n=='_reconstruct' else 'numpy',n)
        raise pickle.UnpicklingError(m+'.'+n)
X=[];Y=[]
with tarfile.open('data_real/cifar10/cifar-10-python.tar.gz') as t:
    for i in range(1,6): d=U(t.extractfile(f'cifar-10-batches-py/data_batch_{i}'),encoding='bytes').load(); X.append(d[b'data']); Y+=d[b'labels']
X=np.concatenate(X).reshape(-1,3,32,32); Y=np.array(Y); sys.path.insert(0,'study'); from real_tasks import cifar_labels; assert (cifar_labels()[0]==Y).all(); print('label order matches the images',len(Y),flush=True)
torch.set_num_threads(10); m=R(); m.load_state_dict(torch.load('data_real/resnet18/resnet18-f37072fd.pth',weights_only=True)); m.eval(); mu=torch.tensor([.485,.456,.406])[:,None,None]; sd=torch.tensor([.229,.224,.225])[:,None,None]; out=[]; t=time.time()
N=int(sys.argv[1]) if len(sys.argv)>1 else len(X)
with torch.inference_mode():
    for i in range(0,N,128):
        x=torch.nn.functional.interpolate(torch.from_numpy(X[i:min(i+128,N)]).float()/255,size=224,mode='bilinear',align_corners=False); out.append(m((x-mu)/sd).numpy())
print('images/s',round(N/(time.time()-t),1)); 
if N==len(X): np.savez_compressed('data_real/cifar10/features.npz',X=np.concatenate(out).astype(np.float32))
