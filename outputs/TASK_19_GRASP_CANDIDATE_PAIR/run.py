from pathlib import Path
import csv,inspect,json,sys,time,copy,collections,os
from multiprocessing import Pool
from scipy.optimize import least_squares
OUT=Path(__file__).resolve().parent
root=Path.cwd()
src=OUT.parent/'TASK_17_REVO_CONTACT_IK'/'run.py'
source=src.read_text().split('if __name__==')[0]
B={}
ANGLES=(0,-4,4,-8,8)
info={}
def calibrate(k):
 d=dict(__file__=str(OUT/'run.py'))
 exec(compile(source.replace("k='002'","k="+repr(k),1),str(src),'exec'),d)
 return d
def gen(k):
 e=calibrate(k)
 b,np,mj,Q,ref,truth=[e[x] for x in ('b','np','mj','Q','ref','truth')]
 anchored=e['observed'];goals=e['goals'];pre=e['pre']
 pose=np.asarray(ref['palm_relative_pose'])
 bags=dict(rigid=[],contact=[])
 for a in ANGLES:
  rot=b.ex.rot(a)
  old=copy.deepcopy(ref)
  old['palm_relative_pose']=[*(rot@pose[:3]),*b.ex.quat(rot@b.ex.mat(pose[3:]))]
  old['approach_direction']=(rot@ref['approach_direction']).tolist()
  G=truth[:3]+(goals@rot.T)@Q.T
  def cost(x):return np.r_[((anchored(x)-G)*1000).ravel(),x[:3]*25]
  u=least_squares(cost,np.r_[np.zeros(3),pre+.52*(b.MOTOR_LIMIT-pre)],bounds=(np.r_[[-.012]*3,pre],np.r_[[.012]*3,b.MOTOR_LIMIT]),diff_step=.001,max_nfev=150,ftol=1e-8)
  fit=float(np.linalg.norm(anchored(u.x)-G,axis=1).max()*1000)
  new=copy.deepcopy(ref)
  new['palm_relative_pose'][:3]=(pose[:3]+Q.T@u.x[:3]).tolist()
  new['hand_close_6d']=u.x[3:].tolist()
  bags['rigid'].append(dict(angle=a,fit_max_mm=None,c=old))
  bags['contact'].append(dict(angle=a,fit_max_mm=fit,c=new))
  print('frozen pair',k,a,'max_fit_mm',fit,flush=True)
 return b,bags
def init():
 global b,np,mj
 import importlib.util
 src=OUT.parent/'TASK_11A_REVO_BENCH/run.py'
 s=importlib.util.spec_from_file_location('bench19',src);b=importlib.util.module_from_spec(s);s.loader.exec_module(b)
 np,mj=b.np,b.mj
 env=dict(b.__dict__,capture={})
 source=inspect.getsource(b.arm_plan)
 key='    V=np.gradient(Q,DT,axis=0)'
 assert source.count(key)==1
 source=source.replace(key,'    capture["Q"]=Q.copy()\n'+key)
 exec(source,env)
 return env
def geomgap(m,est,Q):
 d=b.ex.reset(m,est)
 table=m.geom('scene_task2_table_top').id
 wrist=[j for j in range(m.ngeom) if m.body(int(m.geom_bodyid[j])).name.startswith('right_wrist_') and (m.geom_contype[j] or m.geom_conaffinity[j])]
 assert wrist
 M=mj.mjtGeom
 meshes={}
 for j in wrist:
  if m.geom_type[j]==M.mjGEOM_MESH:
   g=int(m.geom_dataid[j]);a=int(m.mesh_vertadr[g]);n=int(m.mesh_vertnum[g])
   meshes[j]=m.mesh_vert[a:a+n]
 inf=0.06
 for i in range(0,len(Q),20):
  d.qpos[:7]=Q[i];mj.mj_kinematics(m,d)
  top=d.geom_xpos[table,2]+m.geom_size[table,2]
  for j in wrist:
   z=d.geom_xmat[j].reshape(3,3)[2];s=m.geom_size[j];t=m.geom_type[j]
   if j in meshes: dz=float(np.min(meshes[j]@z))
   elif t==M.mjGEOM_BOX:dz=-float(abs(z)@s)
   elif t==M.mjGEOM_SPHERE:dz=-s[0]
   elif t==M.mjGEOM_CAPSULE:dz=-s[0]-s[1]*abs(z[2])
   elif t==M.mjGEOM_CYLINDER:dz=-s[0]*np.linalg.norm(z[:2])-s[1]*abs(z[2])
   elif t==M.mjGEOM_ELLIPSOID:dz=-np.linalg.norm(s*z)
   else:raise ValueError((j,t))
   inf=min(inf,float(d.geom_xpos[j,2]+dz-top))
 return inf*1000

def test(job):
 row,mode,bag=job;k=row['object_id'];j=int(row['scene'])
 e=np.array(json.loads(row['nominal_pose']));truth=np.array(json.loads(row['true_pose']))
 m=b.ex.model(k);b.ex.apply(m,'F1','P0')
 audit=[];choice=None;cmd0=None
 for q in bag:
  c=q['c']
  args=b.pose_world(e,c)
  cache['capture'].clear()
  t=time.perf_counter()
  cmd,why,ik=cache['arm_plan'](m,e,c,*args)
  gap=geomgap(m,e,cache['capture']['Q']) if cmd is not None else None
  best=gap is not None and gap>=2 and (choice is None or round(gap,1)>round(choice['gap'],1))
  r=dict(object_id=k,scene=j,mode=mode,angle=q['angle'],fit_max_mm=q['fit_max_mm'],ik=int(ik),planner_pass=int(cmd is not None),gap=gap,ms=(time.perf_counter()-t)*1000,reason=why or ('wrist_clearance_lt_2mm' if gap<2 else 'pass'))
  audit.append(r)
  if best:choice=r;cmd0=cmd;c0=c
 if choice is not None:
  old=b.arm_plan;b.arm_plan=lambda *_:(cmd0,'',True)
  try:r=b.simulate(k,c0,truth,e,'G1')[0]
  finally:b.arm_plan=old
 else:r=dict(Y1=0,Y2=0,Y3=0,Y4=0,reason='no_candidate')
 p=dict(object_id=k,scene=j,mode=mode,baseline_place=int(row['Y4']),chosen=choice['angle'] if choice else '',wrist_gap_mm=choice['gap'] if choice else '',plan=int(choice is not None),**{a:r.get(a,'') for a in ('Y2','Y3','Y4','deep_any','self_any','reason','placement_error_mm')})
 print(p,flush=True)
 return p,audit
def main():
 global cache
 bags=json.loads((OUT/"FROZEN.json").read_text())["candidate_families"] if (OUT/"FROZEN.json").exists() else {k:gen(k)[1] for k in ("002","021")}
 (OUT/'FROZEN.json').write_text(json.dumps(dict(angles=ANGLES,min_wrist_gap_mm=2,wrist_sampling_ms=50,clearance_metric='lowest wrist collision geometry above extended table-top plane (conservative)',select='max wrist-table distance (rounded 0.1 mm), then frozen order',candidate_families=bags),indent=2))
 os.chdir(root);cache=init()
 hist=[r for r in csv.DictReader((OUT.parent/'TASK_11A_REVO_BENCH'/'REPEAT.csv').open()) if r['mode']=='G1' and r['object_id'] in bags]
 assert len(hist)==20
 for k in bags:b.ex.model(k)
 jobs=[(r,mode,bag) for r in hist for mode,bag in bags[r['object_id']].items()]
 with Pool(8) as p: res=p.map(test,jobs)
 p=[x[0] for x in res];audit=[z for x in res for z in x[1]];b.write(OUT/'PAIRED.csv',p);b.write(OUT/'PLANS.csv',audit)
 for k in ('all','002','021'):
  for mode in ('rigid','contact'):
   a=[r for r in p if r['mode']==mode and (k=='all' or r['object_id']==k)]
   print(k,mode,len(a),{m:sum(int(r[m]) for r in a) for m in ('baseline_place','plan','Y2','Y3','Y4')},collections.Counter(r['reason'] for r in a),flush=True)
if __name__=='__main__':main()
