"""Compare frozen encoder G/H with existing A–F. A CPU self-test never reports Utonia scores."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn
D=Path(__file__).resolve().parent
a=argparse.ArgumentParser()
a.add_argument('--cpu-check',action='store_true')
a.add_argument('--checkpoint',help='Local verified Pointcept Utonia checkpoint (not downloaded by this script)')
q=a.parse_args()
torch.set_num_threads(1)
with np.load(D/'FROZEN_INPUT.npz') as p:z={n:p[n] for n in p.files}
tr=z['train'];y=z['y'];cloud=z['cloud_m']*10
if not q.cpu_check:
 if not torch.cuda.is_available():raise SystemExit('CUDA unavailable: no G/H run')
 if not q.checkpoint or not Path(q.checkpoint).is_file():raise SystemExit('Supply locally approved Utonia checkpoint')
 import utonia
 net=utonia.model.load(q.checkpoint,custom_config=dict(enable_flash=False)).cuda().eval()
 transform=utonia.transform.default(scale=1.,apply_z_positive=True,normalize_coord=True)
 np.random.seed(492026);torch.manual_seed(492026)
 em=[]
 begin=time.perf_counter()
 for i,pc in enumerate(z['cloud_m']):
  p=transform(dict(coord=np.asarray(pc,dtype=np.float32).copy(),color=np.zeros_like(pc,dtype=np.float32),normal=np.zeros_like(pc,dtype=np.float32)))
  with torch.inference_mode():
   f=net({k:(v.cuda() if isinstance(v,torch.Tensor) else v) for k,v in p.items()})
   pooled=f.feat.float().mean(0).cpu().numpy()
  if not np.isfinite(pooled).all():raise RuntimeError(('nonfinite embedding',i))
  em.append(pooled)
 emb=np.stack(em)
 np.save(D/'UTONIA_EMBEDDINGS.npy',emb)
 print('GPU',torch.cuda.get_device_name(),'cuda',torch.version.cuda,'rows',len(emb),'features',emb.shape[1],'wall',time.perf_counter()-begin, 'peak_bytes',torch.cuda.max_memory_allocated(),flush=True)
class PointHead(nn.Module):
 def __init__(self,d):
  super().__init__()
  self.cloud=nn.Sequential(nn.Linear(3,16),nn.ReLU(),nn.Linear(16,24),nn.ReLU(),nn.Linear(24,32),nn.ReLU())
  self.head=nn.Sequential(nn.Linear(d+32,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
 def forward(self,x,p):return self.head(torch.cat((x,self.cloud(p).max(dim=1).values),dim=1)).squeeze(1)
class EncoderHead(nn.Module):
 def __init__(self,d,h):
  super().__init__()
  self.head=nn.Sequential(nn.Linear(d+h,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
 def forward(self,x,p):return self.head(torch.cat((x,p),dim=1)).squeeze(1)
def fit(x,p,factory,seed):
 torch.manual_seed(seed);m=factory();opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01)
 tx,tp,ty=[torch.as_tensor(a,dtype=torch.float32) for a in (x,p,y)]
 for _ in range(80):
  opt.zero_grad();loss=nn.functional.binary_cross_entropy_with_logits(m(tx[tr],tp[tr]),ty[tr]);loss.backward();opt.step()
 with torch.inference_mode():return m(tx,tp).numpy()
def normalized(x):return StandardScaler().fit(x[tr]).transform(x)
scores={'B':z['geom']}
if not q.cpu_check:
 # Compress the frozen representation to 32 dimensions using training rows only, matching the scoring-head budget.
 from sklearn.decomposition import PCA
 ep=PCA(n_components=32,svd_solver='full').fit(emb[tr]).transform(emb)
 ep=normalized(ep)
seeds=(37,137,237)
for name,X in [('base',z['x']),('local',np.c_[z['x'],z['local']])]:
 X=normalized(X)
 scores['C' if name=='base' else 'E']=LogisticRegression(C=1,max_iter=250,random_state=371219).fit(X[tr],y[tr]).decision_function(X)
 scores['D' if name=='base' else 'F']=np.mean([fit(X,cloud,lambda:PointHead(X.shape[1]),s) for s in seeds],axis=0)
 if not q.cpu_check:
  scores['G' if name=='base' else 'H']=np.mean([fit(X,ep,lambda:EncoderHead(X.shape[1],ep.shape[1]),s) for s in seeds],axis=0)
out=[]
for scene in z['test_scenes']:
 k,s=scene.split(':');i=np.flatnonzero((z['obj']==k)&(z['scene']==int(s)) & ~tr)
 for name in ['A',*sorted(scores),'oracle']:
  rank=None; selected='';lift=place=0.
  if len(i):
   yp=y[i]; pp=z['place'][i]
   if name=='oracle':lift,place=yp.max(),pp.max()
   elif name=='A':lift,place=yp.mean(),pp.mean();rank=.5 if len(set(yp))==2 else None
   else:
    sc=scores[name][i]; j=np.argmax(sc);lift,place=yp[j],pp[j];selected=z['family'][i[j]]
    diff=sc[yp==1][:,None]-sc[yp==0]
    if diff.size:rank=float(np.mean((diff>1e-9)+.5*(abs(diff)<=1e-9)))
  out.append(dict(object_id=k,scene=int(s),method=name,eligible=len(i),lift=float(lift),place=float(place),chosen=selected,pair=rank))
with (D/('CPU_BASELINES.csv' if q.cpu_check else 'GPU_COMPARISON.csv')).open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
print('CPU baselines only' if q.cpu_check else 'G/H scored','scenes',len(z['test_scenes']),'data',len(y),flush=True)
