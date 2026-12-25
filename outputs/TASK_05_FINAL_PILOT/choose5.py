from setup5 import *
local()
from plan_day1 import *
from poses import nominal
from scipy.stats import qmc
import multiprocessing as mp,pandas as pd
from scipy.special import expit
from types import SimpleNamespace
def pose(k,j):
 x,y,a=scenes[j]
 p=settle(k,.001)[-1,1:8].copy()
 p[:2]=[x*.001,y*.001];p[3:]=quat(rot(a)@mat(p[3:]))
 return p
def observe(k):
 m=model(k);cam=m.cam('head_rgbd').id;opt=mj.MjvOption();opt.geomgroup[5]=0;opt.sitegroup[:]=0
 with mj.Renderer(m,height=720,width=1280) as r:
  for j in range(10):
   p=pose(k,j);d=reset(m,p);r.update_scene(d,'head_rgbd',scene_option=opt)
   r.enable_depth_rendering();depth=r.render().copy();r.disable_depth_rendering()
   r.enable_segmentation_rendering();seg=r.render().copy();r.disable_segmentation_rendering()
   v,u=np.where((seg[:,:,0]==m.geom('surface').id)&(seg[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM)))
   z=depth[v,u].astype(float);assert len(z)>=1024
   pc=np.c_[(u-639.5)*z/360,(359.5-v)*z/360,-z]@d.cam_xmat[cam].reshape(3,3).T+d.cam_xpos[cam]
   hi=pc.max(0);center=(pc.min(0)+hi)/2;center[2]=(hi[2]+table_z)/2
   rel=(pc[np.random.default_rng(330+j).choice(len(pc),1024,replace=False)]-center).astype('f')
   np.savez(W/f'{k}_{j}.npz',cloud=rel,center=center)
   yield dict(object_id=k,scene=j,n_pixels=len(z),truth=json.dumps(p.tolist()),observation=f'{k}_{j}.npz',estimate=json.dumps([*center,1,0,0,0]))
def proposed(k,obs,x):
 kw=nominal(objects[k][2]);kw['z']=objects[k][3]
 for axis,val in zip(['a','z','x','y','roll','pitch'],x[:6]*[13,9,8,10,6,5]):
  kw[axis]=kw.get(axis,0)+val
 kw['aux']=x[6]*.15;kw['dist']=75+8*x[7]
 c=candidate(k,obs,**kw)
 c['hand_pregrasp_6d']=((x[8:14]+1)*np.array([.055,.13,.08,.08,.08,.08])).tolist()
 limits=np.array([1.03,1.57,1.41,1.41,1.41,1.41]);close=np.array(c['hand_close_6d'])
 c['hand_close_6d']=(close+np.where(x[14:]>0,np.minimum(limits-close,.12),.25)*x[14:]).tolist()
 return c
def check(job):
 k,obs,c=job;return plan(model(k),obs,c)[1]
def run():
 if not (W/'scenes.csv').exists():
  scene=[]
  for k in objects:
   scene.extend(observe(k));print('camera',k,flush=True)
  pd.DataFrame(scene).to_csv(W/'scenes.csv',index=False)
 # Fresh process for fork pool after EGL
def select():
 scene=pd.read_csv(W/'scenes.csv',dtype={'object_id':str});scene.to_csv(L/'scenes.csv',index=False)
 jobs=[];refs=[]
 for k in objects:
  model(k)
  for i,x in enumerate(qmc.LatinHypercube(20,seed=50500+int(k)).random(200)*2-1):
   j=i%10;obs=np.array(json.loads(scene.query('object_id==@k and scene==@j').iloc[0].estimate));c=proposed(k,obs,x)
   jobs.append((k,obs,c))
   refs.append(dict(candidate=f'{k}_{i:03}',object_id=k,scene=j,observation=f'{k}_{j}.npz',**{a:json.dumps(b) if isinstance(b,list) else b for a,b in c.items()}))
 with mp.Pool(12) as pool:reasons=pool.map(check,jobs,chunksize=4)
 t=pd.DataFrame(refs);t['reject']=reasons;t['pool']=t.reject.eq('')
 t.to_csv(L/'candidates.csv',index=False)
 import dataset
 dataset.D=W
 src=(U/'dataset.py').read_text();exec(src[src.index('def features('):src.index('def outcomes(')].replace('== 500','== 1000'),dataset.__dict__)
 X=dataset.features(t)
 sys.path.insert(0,str(V));os.chdir(V);import select_models as sm
 assert list(X)==list(sm.X)
 sm.X=X;sm.cand=t.set_index('candidate');sm.D=W
 weights=json.load(open(L/'weights.json'))
 class Scale:
  def __init__(self,m):self.m=m
  def transform(self,x):return (x-self.m['mu'])/self.m['sd']
  def predict_proba(self,x):
   v=expit(x@self.m['w']+self.m['b']);return np.c_[1-v,v]
 for (k,j),g in t.groupby(['object_id','scene']):
  ix=g[g.pool].candidate.tolist()
  if not ix:continue
  for mid,m in weights.items():
   if m['method']=='D-LR' and m['variant']=='primary':continue
   def wrap(d,key):return Scale(d),Scale(d),key
   mods={m['method']:wrap(m,mid)}
   if m['variant']=='primary':
    dk='FINAL:primary:D-LR:0';mods['D-LR']=wrap(weights[dk],dk)
   sm.choose('TEST','FINAL',k,j,ix,mods,m['variant'],m['rep'])
 out=pd.DataFrame(sm.selected).drop(columns='inference_us')
 out.to_csv(L/'choices.csv',index=False);pd.DataFrame(sm.scores).to_csv(L/'scores.csv',index=False)
 print(t.groupby(['object_id','scene']).pool.sum().unstack().to_string())
 print(out.groupby('pool_key').choice.nunique().sum())
if __name__=='__main__':
 if sys.argv[1]=='observe':run()
 else:select()
