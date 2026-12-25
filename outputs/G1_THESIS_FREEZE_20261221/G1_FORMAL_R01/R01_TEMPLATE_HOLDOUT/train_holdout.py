import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,csv,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
import joblib

p=argparse.ArgumentParser()
p.add_argument('--features',type=Path,required=True)
p.add_argument('--mask',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--embedding',type=Path)
p.add_argument('--device',default='cpu')
a=p.parse_args()
a.output.mkdir(exist_ok=False)
d=a.output
(d/'weights').mkdir()
F=a.features
with np.load(F/'PREGRASP_FEATURES_R01.npz',allow_pickle=False) as f:
 z={n:f[n] for n in ('x','local','cloud_m','geom','obj','scene','family','y','place','internal_dev')}
with np.load(a.mask,allow_pickle=False) as mask:
 fit=mask['fit'];val=mask['val']
assert not np.any(fit & z['internal_dev']) and not np.any(val & ~z['internal_dev'])
assert not set(z['family'][fit]) & set(z['family'][val])
assert not set(z['scene'][fit])&set(z['scene'][val])
with open(F/'SCENE_GROUPS.csv') as f:
 scenes=[s for s in csv.DictReader(f) if s['internal_role']=='internal_dev']
assert len(scenes)==192 and len({s['scene_id'] for s in scenes})==192
Y=z['y']; P=z['place']
assert ((Y==0)|(Y==1)).all() and np.all(P<=Y)
for s in scenes:
 s['idx']=np.flatnonzero(val & (z['scene']==s['scene_id']))
 assert len(s['idx'])<=int(s['eligible'])
assert sum(len(s['idx']) for s in scenes)==int(val.sum())
seeds=(37,137,237,337,437)
epochs=80
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
dev=torch.device(a.device)
if dev.type=='cuda':
 os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
def sync():
 if dev.type=='cuda':torch.cuda.synchronize()
def t(x):
 return torch.as_tensor(x,dtype=torch.float32,device=dev)
def status(info):
 tmp=d/'progress.tmp'
 tmp.write_text(json.dumps(info))
 tmp.replace(d/'progress.json')
def append(path,row):
 first=not path.exists()
 with path.open('a',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(row))
  if first:w.writeheader()
  w.writerow(row)
xs={}; scalers={}
for k,v in [('base',z['x']),('local',np.c_[z['x'],z['local']])]:
 sc=StandardScaler().fit(v[fit])
 xs[k]=sc.transform(v).astype(np.float32)
 scalers[k]=sc
assert int(scalers['base'].n_samples_seen_)==int(fit.sum())
assert int(scalers['local'].n_samples_seen_)==int(fit.sum())
emb=None
if a.embedding:
 em=np.load(a.embedding,allow_pickle=False)
 assert em.shape==(5650,486) and np.isfinite(em).all()
 pc=PCA(n_components=32,svd_solver='full').fit(em[fit])
 ee=pc.transform(em)
 sc=StandardScaler().fit(ee[fit])
 emb=sc.transform(ee).astype(np.float32)
 scalers.update(utonia_pca=pc,utonia_scaler=sc)
joblib.dump(scalers,d/'weights'/'preprocessing.joblib')
class Head(nn.Module):
 def __init__(self,dim,point,ep=32):
  super().__init__()
  self.point=point
  self.cloud=nn.Sequential(nn.Linear(3,16),nn.ReLU(),nn.Linear(16,24),nn.ReLU(),nn.Linear(24,32),nn.ReLU()) if point else nn.Identity()
  self.head=nn.Sequential(nn.Linear(dim+(32 if point else ep),32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
 def forward(self,x,p):
  v=self.cloud(p)
  if self.point:v=v.max(dim=1).values
  return self.head(torch.cat((x,v),dim=1)).squeeze(1)
def latency(fn):
 sync()
 for _ in range(5):fn()
 sync()
 vals=[]
 for _ in range(5):
  start=time.perf_counter()
  for __ in range(30):fn()
  sync()
  vals.append((time.perf_counter()-start)*1000/30)
 return float(np.median(vals))
def evaluate(group,seed,score,ms):
 assert score.shape==(len(Y),) and np.isfinite(score).all()
 for ob in ['ALL',*sorted({s['object_id'] for s in scenes})]:
  ss=[s for s in scenes if ob in ('ALL',s['object_id'])]
  idx=np.concatenate([s['idx'] for s in ss])
  yy=Y[idx]
  auc=roc_auc_score(yy,score[idx]) if len(np.unique(yy))==2 else None
  pr=average_precision_score(yy,score[idx]) if len(np.unique(yy))==2 else None
  lifts=[];places=[];upper_l=[];upper_p=[];pairs=[]
  for s in ss:
   ii=s['idx']; yn=Y[ii]; pn=P[ii]; ranking=None; pick=''
   if len(ii):
    if group=='A':
     l=yn.mean();pl=pn.mean()
    else:
     j=ii[np.argmax(score[ii])]
     l=Y[j];pl=P[j];pick=z['family'][j]
    diff=score[ii[yn==1]][:,None]-score[ii[yn==0]]
    if diff.size:ranking=float(((diff>1e-9)+.5*(np.abs(diff)<=1e-9)).mean())
    u=yn.max();v=pn.max()
   else:l=pl=u=v=0.
   lifts.append(l);places.append(pl);upper_l.append(u);upper_p.append(v)
   if ranking is not None:pairs.append(ranking)
   if ob=='ALL':
    append(d/'per_scene.csv',dict(method=group,seed=seed,scene_id=s['scene_id'],object_id=s['object_id'],eligible=len(ii),picked=pick,rank=ranking,top1_lift=l,top1_place=pl,oracle_lift=u,oracle_place=v))
  append(d/'per_seed.csv',dict(method=group,seed=seed,object_id=ob,scenes=len(ss),eligible=len(idx),positives=int(yy.sum()),mixed_scenes=len(pairs),roc_auc=auc,pr_auc_ap=pr,rank=np.mean(pairs) if pairs else None,top1_lift=np.mean(lifts),top1_place=np.mean(places),oracle_lift=np.mean(upper_l),oracle_place=np.mean(upper_p),scoring_ms_per_candidate=ms if ob=='ALL' else None))

if not a.embedding:
 for group,k in [('C','base'),('E','local')]:
  m=LogisticRegression(C=1,max_iter=250,random_state=371219).fit(xs[k][fit],Y[fit])
  wp=d/'weights'/f'{group}.joblib'
  joblib.dump(m,wp)
  mr=joblib.load(wp)
  assert np.allclose(m.decision_function(xs[k][val][:16]),mr.decision_function(xs[k][val][:16]))
  xx=xs[k][val][:1]
  evaluate(group,'fixed',m.decision_function(xs[k]),latency(lambda:m.decision_function(xx)))
else:
 assert np.isfinite(emb).all()
train_groups=[('G','base'),('H','local')] if a.embedding else [('D','base'),('F','local')]
scores={}
total=len(train_groups)*len(seeds)*epochs
done=0; begin=time.monotonic()
status(dict(stage='training',method=train_groups[0][0],seed=seeds[0],epoch=0,epochs=epochs,completed=0,total=total,eta_s=None))
for g,k in train_groups:
 xx=t(xs[k]); pp=t((10*z['cloud_m']) if g in 'DF' else emb); yy=t(Y)
 fi=torch.as_tensor(np.flatnonzero(fit),device=dev)
 vi=torch.as_tensor(np.flatnonzero(val),device=dev)
 for seed in seeds:
  torch.manual_seed(seed)
  m=Head(xx.shape[1],g in 'DF').to(dev);m.train()
  opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01)
  for epoch in range(1,epochs+1):
   opt.zero_grad()
   tr=0.
   for idx in fi.split(256):
    loss=nn.functional.binary_cross_entropy_with_logits(m(xx[idx],pp[idx]),yy[idx],reduction='sum')/len(fi)
    tr+=loss.detach()
    loss.backward()
   opt.step()
   with torch.inference_mode():
    vs=sum(nn.functional.binary_cross_entropy_with_logits(m(xx[idx],pp[idx]),yy[idx],reduction='sum') for idx in vi.split(256))/len(vi)
   done+=1
   row=dict(method=g,seed=seed,epoch=epoch,train_loss=float(tr),validation_loss=float(vs),elapsed_s=round(time.monotonic()-begin,2))
   assert math.isfinite(row['train_loss']) and math.isfinite(row['validation_loss'])
   append(d/'curves.csv',row)
   info=dict(stage='training',**row,epochs=epochs,completed=done,total=total,eta_s=round((time.monotonic()-begin)*(total-done)/done))
   status(info)
  m.eval()
  with torch.inference_mode():
   score=torch.cat([m(x,p).cpu() for x,p in zip(xx.split(256),pp.split(256))]).numpy()
   one=int(vi[0]); ms=latency(lambda:m(xx[one:one+1],pp[one:one+1]))
  wp=d/'weights'/f'{g}_{seed}.pt'
  torch.save(m.state_dict(),wp)
  new=Head(xx.shape[1],g in 'DF').to(dev).eval()
  new.load_state_dict(torch.load(wp,weights_only=True,map_location=dev))
  with torch.inference_mode(): assert np.allclose(new(xx[one:one+1],pp[one:one+1]).cpu().numpy()[0],score[one],atol=2e-5)
  scores[f'{g}_{seed}']=score[val]
  evaluate(g,seed,score,ms)
  print(g,seed,'done',round(time.monotonic()-begin),flush=True)
np.savez_compressed(d/'validation_predictions.npz',scene=z['scene'][val],candidate=z['family'][val],**scores)
with (d/'per_seed.csv').open() as f:r=list(csv.DictReader(f))
metric=['roc_auc','pr_auc_ap','rank','top1_lift','top1_place','oracle_lift','oracle_place','scoring_ms_per_candidate']
for key in sorted({(v['method'],v['object_id']) for v in r}):
 rr=[v for v in r if (v['method'],v['object_id'])==key]
 out={k:rr[0][k] for k in ['method','object_id','scenes','eligible','positives','mixed_scenes']}
 out['runs']=len(rr)
 for m in metric:
  vv=[float(v[m]) for v in rr if v[m] not in ('','None')]
  out[m+'_mean']=np.mean(vv) if vv else None
  out[m+'_sd']=np.std(vv,ddof=1) if len(vv)>1 else None
 append(d/'summary.csv',out)
status(dict(stage='done',completed=done,total=total,eta_s=0))

