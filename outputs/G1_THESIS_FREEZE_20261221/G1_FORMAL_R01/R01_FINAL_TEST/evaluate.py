import ast,csv,sys,collections as C
from pathlib import Path
import numpy as np,torch,joblib
from torch import nn
from sklearn.metrics import roc_auc_score,precision_recall_curve,auc,average_precision_score
torch.set_num_threads(4)
R=Path(__file__).resolve().parent
T=R.parent/'R01_INTERNAL_TRAINING'
K=R.parent/'R01_FROZEN_BATCH'
p=ast.parse((T/'train.py').read_text())
node=next(n for n in p.body if isinstance(n,ast.ClassDef) and n.name=='Head')
exec(compile(ast.Module(body=[node],type_ignores=[]),str(T/'train.py'),'exec'))
def read(path):return list(csv.DictReader(path.open()))
def write(path,rs):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
z=np.load(R/'TEST_PREGRASP.npz',allow_pickle=False)
rows=read(R/'MASTER_TEST_LABELS.csv')
valid=[r for r in rows if r['plan']=='1']
sc=read(K/'locked_test_SCENES.csv')
assert len(rows)==1050 and len(sc)==150
assert [(r['scene'],r['family']) for r in valid]==list(zip(z['scene'],z['family']))
Y=np.array([int(r['qualified_lift']) for r in valid]);P=np.array([int(r['place']) for r in valid]); assert np.all(P<=Y)
n=len(Y); scores={}
seeds=(37,137,237,337,437)
def Xk(k):
 return z['x'] if k=='base' else np.c_[z['x'],z['local']]
if n:
 cpu=joblib.load(T/'CPU_AF/weights/preprocessing.joblib')
 gpu=joblib.load(T/'GPU_GH/weights/preprocessing.joblib')
 em=np.load(R/'UTONIA_EMBEDDINGS.npy',allow_pickle=False)
 assert em.shape==(n,486) and np.isfinite(em).all()
 ep=gpu['utonia_scaler'].transform(gpu['utonia_pca'].transform(em)).astype(np.float32)
 for g,k in [('C','base'),('E','local')]:
  xx=cpu[k].transform(Xk(k)).astype(np.float32)
  scores[g,'fixed']=joblib.load(T/'CPU_AF/weights'/f'{g}.joblib').decision_function(xx)
 for g,k in [('D','base'),('F','local'),('G','base'),('H','local')]:
  sg,ispoint=('CPU_AF',True) if g in 'DF' else ('GPU_GH',False)
  sup=(cpu if ispoint else gpu)
  X=torch.from_numpy(sup[k].transform(Xk(k)).astype(np.float32))
  B=torch.from_numpy(z['cloud_m']*10 if ispoint else ep)
  for seed in seeds:
   m=Head(X.shape[1],ispoint).eval()
   m.load_state_dict(torch.load(T/sg/'weights'/f'{g}_{seed}.pt',map_location='cpu',weights_only=True))
   with torch.inference_mode():scores[g,str(seed)]=m(X,B).numpy()
else:
 for g in 'CE':scores[g,'fixed']=np.empty(0)
 for g in 'DFGH':
  for s in seeds:scores[g,str(s)]=np.empty(0)
scores['A','fixed']=np.zeros(n)
scores['B','fixed']=z['geom']
assert all(np.isfinite(x).all() for x in scores.values())
np.savez_compressed(R/'FROZEN_PREDICTIONS.npz',scene=z['scene'],family=z['family'],**{'_'.join(k):v for k,v in scores.items()})
si={s['scene_id']:np.flatnonzero(z['scene']==s['scene_id']) for s in sc}
oo={x['object_id']:[] for x in sc}
for i,s in enumerate(sc):oo[s['object_id']].append(s)
sm=[]; ssout=[]; per_object_plan=[]
for ob,ss in oo.items():
 rr=[r for r in rows if r['object_id']==ob]
 ep=[r for r in valid if r['object_id']==ob]
 per_object_plan.append(dict(object_id=ob,scenes=len(ss),attempts=len(rr),planned=len(ep),rejected=len(rr)-len(ep),plan_rate=len(ep)/len(rr),empty_scenes=sum(len(si[s['scene_id']])==0 for s in ss),qualified_lift=sum(int(r['qualified_lift']) for r in ep),complete_pick_place=sum(int(r['place']) for r in ep)))
write(R/'PLANNING_BY_OBJECT.csv',per_object_plan)
def calc(g,sd,ob,ss,score):
 ii=np.concatenate([si[s['scene_id']] for s in ss])
 lucky=len(np.unique(Y[ii]))==2
 ra=roc_auc_score(Y[ii],score[ii]) if lucky else None
 if g=='A' and lucky:pr=ap=Y[ii].mean()
 elif lucky:
  precision,recall,_=precision_recall_curve(Y[ii],score[ii]);pr=auc(recall,precision);ap=average_precision_score(Y[ii],score[ii])
 else:pr=ap=None
 vl=[];vp=[];ol=[];op=[];vv=[]
 for s in ss:
  ii=si[s['scene_id']];rk=None;pick=''
  l=p=u=w=0.
  if len(ii):
   yy=Y[ii];pp=P[ii]
   if g=='A':l=yy.mean();p=pp.mean()
   else:
    q=ii[np.argmax(score[ii])];l=Y[q];p=P[q];pick=valid[q]['family']
   u=yy.max();w=pp.max()
   dif=score[ii[yy==1]][:,None]-score[ii[yy==0]]
   if dif.size:rk=float(((dif>1e-9)+.5*(np.abs(dif)<=1e-9)).mean());vv.append(rk)
  vl.append(l);vp.append(p);ol.append(u);op.append(w)
  if ob=='ALL':ssout.append(dict(method=g,seed=sd,object_id=s['object_id'],scene_id=s['scene_id'],eligible=len(ii),picked=pick,rank=rk,top1_lift=l,top1_place=p,oracle_lift=u,oracle_place=w))
 return dict(method=g,seed=sd,object_id=ob,scenes=len(ss),mixed_scenes=len(vv),auc=ra,pr_auc=pr,ap=ap,rank=np.mean(vv) if vv else None,top1_lift=np.mean(vl),top1_place=np.mean(vp),oracle_lift=np.mean(ol),oracle_place=np.mean(op),gap_lift=np.mean(ol)-np.mean(vl),gap_place=np.mean(op)-np.mean(vp))
metrics=('auc','pr_auc','ap','rank','top1_lift','top1_place','oracle_lift','oracle_place','gap_lift','gap_place')
for (g,sd),score in sorted(scores.items()):
 rr=[calc(g,sd,ob,ss,score) for ob,ss in oo.items()]; sm.extend(rr)
 sm.append(calc(g,sd,'ALL',sc,score))
 mm=dict(method=g,seed=sd,object_id='OBJECT_MACRO',scenes=150,mixed_scenes=sum(v['mixed_scenes'] for v in rr))
 for k in metrics:
  a=[r[k] for r in rr if r[k] is not None];mm[k]=np.mean(a) if a else None
 sm.append(mm)
write(R/'PER_SEED.csv',sm); write(R/'PER_SCENE.csv',ssout)
allout=[]
for g,ob in sorted({(r['method'],r['object_id']) for r in sm}):
 a=[r for r in sm if (r['method'],r['object_id'])==(g,ob)]
 r=dict(method=g,object_id=ob,seeds=len(a),scenes=a[0]['scenes'],mixed_scenes=a[0]['mixed_scenes'])
 for key in metrics:
  v=[x[key] for x in a if x[key] is not None]
  r[key+'_mean']=np.mean(v) if v else None;r[key+'_sd']=np.std(v,ddof=1) if len(v)>1 else None
 allout.append(r)
write(R/'FINAL_SUMMARY.csv',allout)
d={(q['method'],q['seed'],q['object_id']):q for q in sm}
pairs=[]
for a,b in [('D','F'),('G','H'),('F','H'),('C','E')]:
 for s in ('fixed',) if a=='C' else tuple(map(str,seeds)):
  for ob in ['ALL','OBJECT_MACRO',*oo.keys()]:
   x=d[a,s,ob];y=d[b,s,ob]
   pairs.append(dict(contrast=b+'-'+a,seed=s,object_id=ob,**{k:y[k]-x[k] if x[k] is not None and y[k] is not None else None for k in metrics}))
write(R/'PAIRED_DELTAS.csv',pairs)
rep=[];seen=set()
for r in rows:
 k=r['object_id']; s=r['scene']; family=r['family']
 if r['place']=='1':continue
 stage='localization' if r['reason']=='localization_failed' else 'planning' if r['plan']=='0' else 'unstable_lift' if r['qualified_lift']=='0' else 'after_lift'
 if (k,stage) in seen:continue
 seen.add((k,stage))
 j=['original','low','high','side_left','side_right','lighter_close','tripod'].index(family)
 video=R/'runs'/k/f'{k}_{s}_{j}_expand_from_upright.npz'; rgb=R/'runs'/k/f'{k}_{s}_rgbd.npz'
 rep.append(dict(object=k,scene=s,family=family,stage=stage,reason=r['reason'],rgbd=str(rgb.relative_to(R)) if rgb.exists() else '',trace=str(video.relative_to(R)) if video.exists() else ''))
write(R/'REPRESENTATIVE_FAILURES.csv',rep)
for r in per_object_plan:print(r)
for r in allout:
 if r['object_id']=='ALL': print(r)

