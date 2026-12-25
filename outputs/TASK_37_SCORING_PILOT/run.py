from pathlib import Path
from time import perf_counter_ns
import collections,csv,json
import numpy as np
from scipy.spatial.transform import Rotation
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
torch.set_num_threads(1)
D=Path(__file__).resolve().parent;L=D.parent/'TASK_36_RANKING_LABEL_EXPANSION';V=D.parent/'TASK_32_RGBD_POSE_PAIR'
def mat(q):return Rotation.from_quat(q,scalar_first=True).as_matrix()
def points(k,i):
 with np.load((L if k=='004' else V)/f'{k}_{i}_rgbd.npz') as z:
  dep=z['depth_m'];h,w=dep.shape;v,u=np.where(z['foreground']);d=dep[v,u];f=float(z['focal'])
  return np.c_[(u-(w-1)/2)*d/f,((h-1)/2-v)*d/f,-d]@z['R'].T+z['t']
def feat(row):
 k=row['object_id'];i=int(row['scene']);P=points(k,i)
 c=json.loads(row['pose']);x=np.array(json.loads(row['estimate']));r=np.array(c['palm_relative_pose'])
 R=mat(x[3:]); palm=x[:3]+R@r[:3]; R_hand=R@mat(r[3:])
 loc=(P-palm)@R_hand
 reach=np.linalg.norm(loc,axis=1)
 H=abs(palm[2]-np.median(P[:,2]))
 C=np.mean(np.array(c['hand_close_6d'])-np.array(c['hand_pregrasp_6d']))
 A=np.quantile(reach,.1)
 # Fixed heuristic: prefer the central object band, nearby visible surface, and more closing travel.
 geom=-H-.30*A+.012*C
 f=np.r_[r[:3]*10,mat(r[3:]).ravel(),c['approach_direction'],c['hand_pregrasp_6d'],c['hand_close_6d'],H*10,A*10,C]
 ids=np.random.default_rng(371000+int(k)*100+i).choice(len(loc),256,replace=len(loc)<256)
 return f,loc[ids]*10,geom
class Net(nn.Module):
 def __init__(self,d):
  super().__init__()
  self.cloud=nn.Sequential(nn.Linear(3,16),nn.ReLU(),nn.Linear(16,24),nn.ReLU(),nn.Linear(24,32),nn.ReLU())
  self.head=nn.Sequential(nn.Linear(d+32,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
 def forward(self,f,p):return self.head(torch.cat((f,self.cloud(p).max(dim=1).values),dim=1)).squeeze(1)
def fit(f,p,y,mask,seed,zero=False):
 torch.manual_seed(seed)
 m=Net(f.shape[1]);o=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01)
 loss=nn.BCEWithLogitsLoss()
 pp=torch.zeros_like(p) if zero else p
 for _ in range(80):
  o.zero_grad();v=loss(m(f[mask],pp[mask]),y[mask]);v.backward();o.step()
 with torch.no_grad(): val=m(f,pp).numpy()
 return m,val
def pair(y,s):
 u=np.flatnonzero(y==1);v=np.flatnonzero(y==0)
 if not len(u)*len(v):return None
 dd=s[u][:,None]-s[v]
 return float(np.mean((dd>1e-9)+.5*(abs(dd)<=1e-9)))
if __name__=='__main__':
 rows=list(csv.DictReader(open(L/'NEW_LABELS.csv')))
 eligible=[r for r in rows if r['plan']=='1']
 groups=collections.defaultdict(list)
 for i,r in enumerate(eligible):groups[r['split'],r['object_id'],int(r['scene'])].append(i)
 assert len(groups)==16 and len(rows)==112 and len(eligible)==100
 mask=np.array([r['split']=='training_pool' for r in eligible])
 f,p,g=map(np.array,zip(*map(feat,eligible)))
 y=np.array([int(r['qualified_lift']) for r in eligible]);place=np.array([int(r['place']) for r in eligible])
 sc=StandardScaler().fit(f[mask]);x=sc.transform(f)
 lr=LogisticRegression(C=1.,max_iter=250,random_state=371219).fit(x[mask],y[mask])
 ft,pt,yt=[torch.as_tensor(z,dtype=torch.float32) for z in (x,p,y)]
 methods={'geometry':g,'logistic':lr.decision_function(x)}
 packed={}
 for label,zero in [('pointnet',False),('pointnet_no_cloud',True)]:
  kv=[fit(ft,pt,yt,mask,s,zero) for s in (37,137,237)]
  packed[label]=[m for m,_ in kv];methods[label]=np.mean([q for _,q in kv],axis=0)
  for j,(m,q) in enumerate(kv):torch.save(m.state_dict(),D/f'{label}_seed{j}.pt')
 per=[];summary=[]
 for (split,k,scene),ix in groups.items():
  if split=='training_pool': continue
  ii=np.array(ix);ys=y[ii];pp=place[ii]
  for name in ('random','geometry','logistic','pointnet','pointnet_no_cloud','oracle'):
   score=methods.get(name,np.zeros(len(y)))[ii]
   if name=='random': yl=float(ys.mean());yp=float(pp.mean());order=pair(ys,score);pick=''
   elif name=='oracle': yl=int(ys.max());yp=int(pp.max());order=None;pick=''
   else:
    j=ii[int(score.argmax())];yl=int(y[j]);yp=int(place[j]);order=pair(ys,score);pick=eligible[j]['family']
   per.append(dict(split=split,object_id=k,scene=scene,method=name,lift=yl,place=yp,pair_accuracy=order,first_choice=pick,n_feasible=len(ii)))
 for split in ('heldout_pose','heldout_object'):
  for name in dict.fromkeys(r['method'] for r in per):
   a=[r for r in per if (r['split'],r['method'])==(split,name)]
   scores=[r['pair_accuracy'] for r in a if r['pair_accuracy'] is not None]
   r=dict(split=split,method=name,n=len(a),lift=sum(r['lift'] for r in a),place=sum(r['place'] for r in a),mean_scene_pair_accuracy=float(np.mean(scores)) if scores else None,n_mixed=len(scores))
   summary.append(r);print(r,flush=True)
 test_ids=np.flatnonzero(~mask)
 def infer(name,i):
  if name=='random':return rng.random()
  if name=='geometry':return -.3*f[i,-2]/10-f[i,-3]/10+.012*f[i,-1]
  if name=='logistic':return lr.decision_function(x[i:i+1])
  h=torch.zeros_like(pt[i:i+1]) if name.endswith('no_cloud') else pt[i:i+1]
  with torch.no_grad():return [m(ft[i:i+1],h) for m in packed[name]]
 rng=np.random.default_rng(42); times={}
 for n in ('random',*methods):
  for i in test_ids[:5]:infer(n,i)
  vals=[]
  for i in np.tile(test_ids,12):
   t=perf_counter_ns();infer(n,i);vals.append((perf_counter_ns()-t)/1e6)
  times[n]=float(np.median(vals))
 print('single_candidate_ms',times,flush=True)
 for name,data in [('TOP1',per),('SUMMARY',summary)]:
  with (D/f'{name}.csv').open('w',newline='') as o:
   w=csv.DictWriter(o,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 (D/'METADATA.json').write_text(json.dumps(dict(train_candidates=int(mask.sum()),pointnet_seeds=[37,137,237],epochs=80,latency_ms_excludes_depth_preprocessing=times,policy='same eligible pool, one top1; random expectation exact; oracle uses labels for bounds only',geometry_rule='minus palm height deviation minus .3 nearby surface distance plus .012 mean closing travel'),indent=2))
