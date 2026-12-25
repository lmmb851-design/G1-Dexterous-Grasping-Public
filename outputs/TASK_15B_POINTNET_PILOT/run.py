import csv,os,json,importlib.util,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
D=Path(__file__).resolve().parent
O=D.parent
F=O/'TASK_03_LEARNING_PILOT'/'CANDIDATE_DATASET'
P=O/'TASK_04_ROBUSTNESS_PILOT'
def rd(f):return list(csv.DictReader(f.open()))
def sv(f,rs):
 rs=list(rs)
 with f.open('w',newline='') as z:
  w=csv.DictWriter(z,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
raw=rd(F/'trials.csv')
assert len(raw)==2500 and {(r['mode'],r['group']) for r in raw}=={('F1','P0')}
raw=[r for r in raw if float(r['mm'])==0]
can={r['candidate']:r for r in rd(F/'candidates.csv')}
plan={r['candidate']:r for r in rd(P/'TABLES'/'nominal_plan.csv')}
assert len(raw)==len(can)==len(plan)==500
assert all(r['executed']==plan[r['candidate']]['pool'] for r in raw)
fx={r['candidate']:r for r in rd(F/'features.csv')}
allnames=[n for n in next(iter(fx.values())) if n!='candidate'];assert len(allnames)==39
src=P/'source'/'policy.py';cur=Path.cwd();os.chdir(src.parent)
sp=importlib.util.spec_from_file_location('original_geometry',src);geom=importlib.util.module_from_spec(sp);sp.loader.exec_module(geom);os.chdir(cur)
ds=sorted([r for r in raw if plan[r['candidate']]['pool']=='1'],key=lambda r:(r['object_id'],int(r['scene']),float(can[r['candidate']]['angle']),r['candidate']))
n=len(ds);assert n==462
elig=np.array([r['explore']=='True' for r in ds])
assert elig.sum()==404
Y=np.array([int(float(r['Y2'])) for r in ds]);Y3=np.array([int(float(r['Y3'])) for r in ds]);Y4=np.array([int(float(r['Y4'])) for r in ds])
objects=np.array([r['object_id'] for r in ds]);scenes=np.array([int(r['scene']) for r in ds])
Ycredible=Y*elig
G=np.zeros(n);cloud=[];controls=[];feat=[]
keys=sorted(set(zip(objects,scenes)))
assert len(keys)==25
for i,r in enumerate(ds):
 c=can[r['candidate']]
 assert (c['object_id'],c['scene'])==(r['object_id'],r['scene'])
 with np.load(F/c['observation']) as z:p=z['cloud'];mu=z['center']
 assert p.shape==(1024,3) and np.isfinite(p).all()
 pose=np.array(json.loads(c['palm_relative_pose']))
 R=Rotation.from_quat(pose[[4,5,6,3]]).as_matrix()
 ids=np.arange(0,1024,4)
 cloud.append((p[ids]-pose[:3])@R/.10)
 feat.append([float(fx[r['candidate']][a]) for a in allnames])
 controls.append([float(fx[r['candidate']][a]) for a in allnames if a.startswith(('palm','rotation','pre','close'))])
for k,j in keys:
 ix=np.flatnonzero((objects==k)&(scenes==j))
 angles=[float(can[ds[i]['candidate']]['angle']) for i in ix]
 with np.load(F/can[ds[ix[0]]['candidate']]['observation']) as z:p=z['cloud'];mu=z['center']
 geom.P['angles']=angles
 values={r['angle']:r['score'] for r in geom.order(dict(x=mu[0],y=mu[1],center_z=mu[2],diameter=np.ptp(p[:,:2],axis=0).mean()),None)[1]}
 G[ix]=[values[v] for v in angles]
C=np.asarray(cloud,dtype=np.float32); U=np.asarray(controls,dtype=np.float32); X=np.array(feat)
torch.set_num_threads(1)
class PN(nn.Module):
 def __init__(self,q):
  super().__init__()
  self.point=nn.Sequential(nn.Linear(3,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU(),nn.Linear(64,96),nn.ReLU())
  self.close=nn.Sequential(nn.Linear(q,32),nn.ReLU())
  self.out=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1))
 def forward(self,p,u):
  a=self.point(p).amax(dim=1); b=self.close(u)
  return self.out(torch.cat([a,b],dim=1)).squeeze(1)
def scores(train,test,seed):
  torch.manual_seed(seed);rg=np.random.default_rng(seed)
  m=PN(U.shape[1]);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
  s=StandardScaler().fit(U[train]);u=torch.tensor(s.transform(U),dtype=torch.float32)
  cloud=torch.tensor(C);y=torch.tensor(Y,dtype=torch.float32)
  for ep in range(40):
    for a in np.array_split(rg.permutation(train),max(1,len(train)//32)):
      opt.zero_grad()
      loss=nn.functional.binary_cross_entropy_with_logits(m(cloud[a],u[a]),y[a])
      loss.backward();opt.step()
  with torch.no_grad():return m(cloud[test],u[test]).numpy()
pred=[]; chosen=[];folds=[]
for proto,g in [('unseen_scene_index',scenes),('unseen_object',objects)]:
 for value in np.unique(g):
  train=np.flatnonzero((g!=value)&elig);test=np.flatnonzero(g==value)
  assert not set(train)&set(test)
  assert not set(zip(objects[train],scenes[train])) & set(zip(objects[test],scenes[test]))
  assert set(Y[train])=={0,1}
  s=StandardScaler().fit(X[train]);m=LogisticRegression(max_iter=2000,C=1,random_state=0).fit(s.transform(X[train]),Y[train])
  lr=m.predict_proba(s.transform(X[test]))[:,1]
  pn=np.stack([scores(train,test,seed) for seed in (17,29,53)])
  allscores={'Geometry':G[test],'LR':lr,'PointNet':pn.mean(0),**{f'PN_{s}':pn[i] for i,s in enumerate((17,29,53))}}
  folds.append(dict(protocol=proto,heldout=str(value),train=len(train),test=len(test),train_positive=int(Y[train].sum()),test_positive_credible=int(Ycredible[test].sum())))
  for j,i in enumerate(test):
   pred.append(dict(protocol=proto,heldout=str(value),candidate=ds[i]['candidate'],object_id=objects[i],scene=scenes[i],raw_Y2=Y[i],eligible_audit=int(elig[i]),credible_Y2=Ycredible[i],**{k:float(v[j]) for k,v in allscores.items()}))
  for k,j in keys:
   loc=np.flatnonzero((objects[test]==k)&(scenes[test]==j))
   if not len(loc):continue
   local_true=Ycredible[test[loc]]
   for method,value2 in allscores.items():
    i=int(test[loc[np.argmax(value2[loc])]])
    chosen.append(dict(protocol=proto,heldout=str(value),object_id=k,scene=j,pool_n=len(loc),credible_positive=int(local_true.sum()),method=method,selected=ds[i]['candidate'],raw_Y2=int(Y[i]),Y2=int(Ycredible[i]),Y3=int(Y3[i]*elig[i]),Y4=int(Y4[i]*elig[i]),invalid=int(not elig[i])))
sv(D/'SCORES.csv',pred);sv(D/'TOP1.csv',chosen);sv(D/'FOLDS.csv',folds)
for proto in ('unseen_scene_index','unseen_object'):
 for method in ('Geometry','LR','PointNet','PN_17','PN_29','PN_53'):
  rs=[r for r in chosen if r['protocol']==proto and r['method']==method]
  print(proto,method,len(rs),[sum(r[f] for r in rs) for f in ('Y2','Y3','Y4','invalid')],flush=True)
print('COMPLETE',len(pred),len(chosen),flush=True)
