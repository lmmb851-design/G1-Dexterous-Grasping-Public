from pathlib import Path
from functools import lru_cache
import ast,csv,hashlib,io,json,multiprocessing as mp,os,re,sys,tarfile
from collections import Counter,defaultdict
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

D=Path(__file__).resolve().parent
base=D.parent
root=base.parent/'G1_repro_20261219'
O=root/'outputs'
bulk=base/'R01_BULK/COMPLETE_RETURN'
os.environ['TASK11_MONITOR']=str(root/'REPRO/native/task11.so')
os.chdir(root)
sys.path.insert(0,str(O/'TASK_11A_REVO_BENCH'))
import run as b
# The independent hand fixture has no object-input dependence in this FK.
# Geometry, tendon coupling and sample fractions are unchanged from the prior experiment.
class HandFixture:
 @lru_cache(None)
 def fixed(self):
  m=b.rig_model('002')
  j=[int(m.joint('right_'+s+'_joint').qposadr[0]) for s in b.CHANNELS]
  return m,j,None,None
 def get(self,k):return self.fixed()
 def sensor(self,k,i):
  p,dep,R,t,f,_=scene_data(k,i);return dep,R,t,f,None
w=HandFixture()
area_names=['thumb_proximal',*[name+'_touch' for name in ('index','middle','ring','pinky')]]
caches={}
current={}
def take_defs(path,names):
 source=ast.parse(path.read_text())
 defs=[f for f in source.body if isinstance(f,ast.FunctionDef) and f.name in names]
 assert {f.name for f in defs}==set(names)
 exec(compile(ast.Module(body=defs,type_ignores=[]),str(path),'exec'),globals())
def read(p):
 with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def sensor_data(inp):
 with np.load(inp,allow_pickle=False) as z:
  dep=z['depth_m']; R=z['R'];t=z['t'];f=float(z['focal']); mask=z['foreground']
 assert dep.ndim==2 and mask.shape==dep.shape and R.shape==(3,3) and t.shape==(3,) and f>0
 h,ww=dep.shape;v,u=np.where(mask);dd=dep[v,u]
 P=np.c_[(u-(ww-1)/2)*dd/f,((h-1)/2-v)*dd/f,-dd]@R.T+t
 assert len(P)>=120 and np.isfinite(P).all()
 return P,dep,R,t,f,len(P)
def scene_data(k,i):return current[k,i]
def points(k,i):return scene_data(k,i)[0]
take_defs(O/'TASK_37_SCORING_PILOT/run.py',('mat','feat'))
take_defs(O/'TASK_42_PRECONTACT_FEATURES/run.py',('prep','local'))
# Feature functions only receive these explicitly allowlisted fields.
allowed=('object_id','scene','pose','estimate')
def predict_inputs(r,i):
 return {k:(str(i) if k=='scene' else r[k]) for k in allowed}
def compute(rr,i,key):
 r=predict_inputs(rr,i)
 x,p,g=feat(r); u=local(r)
 return x,p/10,g,u
def verify_historical():
 task=O/'TASK_36_RANKING_LABEL_EXPANSION'
 old=read(task/'NEW_LABELS.csv')
 with np.load(O/'TASK_49_UTONIA_PILOT/FROZEN_INPUT.npz',allow_pickle=False) as z:
  cases=[]
  for k in ['002','004','021']:
   r=next(r for r in old if r['object_id']==k and r['plan']=='1' and r['split'] in ('training_pool','heldout_object'))
   i=int(r['scene']);where=task if k=='004' else O/'TASK_32_RGBD_POSE_PAIR'
   pp=next(iter(np.flatnonzero((z['obj']==k)&(z['scene']==i)&(z['family']==r['family']))))
   current[k,i]=sensor_data(where/f'{k}_{i}_rgbd.npz')
   x,c,g,u=compute(r,i,k)
   target=(z['x'][pp],z['cloud_m'][pp],z['geom'][pp],z['local'][pp])
   errs=[float(np.max(abs(a-bb))) for a,bb in zip((x,c,g,u),target)]
   assert max(errs)<1e-7,(k,errs)
   cases.append((k,i,r['family'],errs));current.clear();caches.clear()
 return cases
def locate():
 idx={}
 rx=re.compile(r'^(\d{3})_(R01_\d{3}_(?:normal|hard)_\d{3})_rgbd\.npz$')
 def record(n, src):
  m=rx.fullmatch(Path(n).name);assert m,n
  k,s=m.groups();assert s.startswith('R01_'+k+'_') and s not in idx,(s,src,idx.get(s))
  idx[s]=src
 for p in sorted((bulk/'checkpoints').glob('*.tar.gz')):
  with tarfile.open(p,'r:gz') as t:
   for n in t.getnames():
    if n.endswith('_rgbd.npz'):record(n,(str(p),n))
 R=base/'R01_TRAIN_12'
 blocks=[base/'R01_FROZEN_BATCH/SHARD_002_02perband_v2/returned',R/'RETRY022/returned']
 blocks += [R/'returned'/k for k in '003 004 005 006 009 010 013 017 018 021'.split()]
 for q in blocks:
  for p in sorted(q.glob('*_rgbd.npz')):record(p.name,(str(p),None))
 return idx
def make_scene(args):
 sid,i,src,rows=args;k=rows[0]['object_id'];p,n=src
 assert sid.startswith('R01_'+k+'_')
 if n:
  with tarfile.open(p,'r:gz') as t: raw=io.BytesIO(t.extractfile(n).read())
 else:raw=p
 current[k,i]=sensor_data(raw)
 count=current[k,i][-1]
 result=[]
 for rr in rows:
  a,x,g,u=compute(rr,i,k)
  result.append((a,x,g,u))
 current.clear();caches.clear()
 return sid,count,result
if __name__=='__main__':
 check=verify_historical();print('historical parity',check,flush=True)
 rlist=read(bulk/'MASTER_TRAIN_LABELS.csv')
 roster=read(base/'R01_FROZEN_BATCH/train_base_SCENES.csv')
 assert len(roster)==960 and len(rlist)==6720
 allowed_obj=set(r['object_id'] for r in roster)
 legacy_test=set(i[0] for i in json.loads((base/'SPLIT_R01.json').read_text())['roster']['locked_test'])
 assert not allowed_obj&legacy_test
 assert set(r['role'] for r in rlist)=={'train_base'}
 rsc=defaultdict(list)
 for r in rlist:
  if r['plan']=='1':rsc[r['scene_id']].append(r)
 assert sum(map(len,rsc.values()))==5650
 roots=locate()
 assert set(roots)=={r['scene_id'] for r in roster}
 by=defaultdict(list)
 for r in roster:by[r['object_id']].append(r)
 internal=set()
 idx={}
 for k,rs in by.items():
  assert len(rs)==80
  for j,r in enumerate(rs):idx[r['scene_id']]=j
  for band in ('normal','hard'):
   def rank(r):return hashlib.sha256(('R01_INTERNAL_DEV_192641|'+r['scene_id']).encode()).digest()
   keep=sorted([r for r in rs if r['band']==band],key=rank)[:8]
   internal.update(r['scene_id'] for r in keep)
 assert len(internal)==192
 task=[(sid,idx[sid],roots[sid],rr) for sid,rr in sorted(rsc.items())]
 X=[];C=[];G=[];U=[];ys=[];ps=[];objs=[];scene=[];fam=[];dev=[];nr=[]
 with mp.get_context('fork').Pool(4) as pool:
  for j,(sid,count,features) in enumerate(pool.imap(make_scene,task,chunksize=2),1):
   for r,(x,c,g,u) in zip(rsc[sid],features,strict=True):
    X.append(x);C.append(c);G.append(g);U.append(u)
    ys.append(int(r['qualified_lift']));ps.append(int(r['place']));objs.append(r['object_id']);scene.append(sid);fam.append(r['family']);dev.append(sid in internal);nr.append(count)
   if j%100==0 or j==len(task):print('done_scenes',j,'of',len(task),'rows',len(X),flush=True)
 Z=dict(x=np.asarray(X,np.float32),cloud_m=np.asarray(C,np.float32),geom=np.asarray(G,np.float32),local=np.asarray(U,np.float32),y=np.asarray(ys,np.uint8),place=np.asarray(ps,np.uint8),obj=np.asarray(objs),scene=np.asarray(scene),family=np.asarray(fam),internal_dev=np.asarray(dev,bool),raw_points=np.asarray(nr,np.int32))
 assert len({(s,c) for s,c in zip(Z['scene'],Z['family'])})==5650
 assert Z['x'].shape==(5650,30) and Z['cloud_m'].shape==(5650,256,3) and Z['local'].shape==(5650,72)
 assert all(np.isfinite(Z[k]).all() for k in ('x','cloud_m','geom','local'))
 assert Z['y'].sum()==2976 and Z['place'].sum()==2671
 assert set(Z['scene'][Z['internal_dev']]).isdisjoint(Z['scene'][~Z['internal_dev']])
 with (D/'PREGRASP_FEATURES_R01.npz').open('xb') as f:np.savez_compressed(f,**Z)
 with (D/'SCENE_GROUPS.csv').open('x',newline='') as f:
  out=csv.writer(f);out.writerow(('scene_id','object_id','band','internal_role','eligible'))
  for r in roster:
   s=r['scene_id'];out.writerow((s,r['object_id'],r['band'],'internal_dev' if s in internal else 'internal_fit',len(rsc[s])))
 byobj={}
 for k in sorted(allowed_obj):
  flag=Z['obj']==k; byobj[k]=dict(rows=int(flag.sum()),positive=int(Z['y'][flag].sum()),negative=int(flag.sum()-Z['y'][flag].sum()),min_raw_points=int(Z['raw_points'][flag].min()),max_raw_points=int(Z['raw_points'][flag].max()))
 stages=Counter(r['failure_stage_normalized'] for r in rlist)
 result=dict(rows=len(X),shapes={k:list(Z[k].shape) for k in ('x','cloud_m','local')},counts_by_object=byobj,internal_dev_scenes=len(internal),internal_fit_scenes=960-len(internal),internal_dev_rows=int(Z['internal_dev'].sum()),internal_fit_rows=int((~Z['internal_dev']).sum()),raw_frame_count=len(roots),separate_validation_objects='not extracted; previously frozen 4 instances stay separate',blind_test_objects_touched=0,label_balance=dict(positive=2976,negative=2674),outcome_stages=dict(stages),local_stats=dict(constant_local_columns=int(np.sum(np.ptp(Z['local'],axis=0)==0)),min_raw_points=int(Z['raw_points'].min()),max_raw_points=int(Z['raw_points'].max())),historical_numerical_parity=check,feature_input_keys=list(allowed),geometry='pre-grasp scene RGB-D depth, camera calibration, estimated object pose and nominal hand FK; no execution signals or ground-truth pose')
 with (D/'FEATURE_AUDIT.json').open('x') as f:json.dump(result,f,indent=2,ensure_ascii=False)
 print(json.dumps(result,ensure_ascii=False),flush=True)
