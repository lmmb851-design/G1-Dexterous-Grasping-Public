import csv,json,sys,importlib.util,os
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent
p=D.parents[1]
V=D.parent/'TASK_14B_RGBD_NEW_POSES'
K=sys.argv[1]
if K=='002':
 spec=importlib.util.spec_from_file_location('t11a',D.parent/'TASK_11A_REVO_BENCH'/'run.py')
 b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
 m=b.ex.model(K)
else:
 assert K=='013'
 q=D.parent/'TASK_01_FEASIBILITY'
 os.chdir(q);sys.path.insert(0,str(q))
 import execute as e
 m=e.model(K)
# Signed offsets from the frozen template (height mm, approach displacement mm,
# yaw deg, finger closure rad). Full preset retained as one candidate.
design=dict(base=(0,0,0,0), low=( -12,0,0,0),high=(12,0,0,0),
 mild_in=(0,8,0,0),mild_out=(0,-8,0,0),far_out=(0,-16,0,0),
 yaw_left=(0,0,-12,0),yaw_right=(0,0,12,0),
 relaxed=(0,0,0,-.18), relaxed_shift=(8,-8,0,-.18))
def read(j):
 with (V/f'{K}_{j}.csv').open() as f:
  return next(r for r in csv.DictReader(f) if r['group']=='depth')
def grasp(ref,delta):
 z,x,y,f=delta
 c=json.loads(ref);pose=np.array(c['palm_relative_pose']);v=np.array(c['approach_direction'])
 rot=Rotation.from_rotvec([0,0,np.deg2rad(y)])
 pose[:3]=rot.apply(pose[:3])+np.array([0,0,z*.001])+x*.001*v
 R=Rotation.from_quat(pose[[4,5,6,3]])
 quat=(rot*R).as_quat()
 pose[3:]=quat[[3,0,1,2]];c['palm_relative_pose']=pose.tolist()
 c['approach_direction']=rot.apply(v).tolist()
 c['hand_close_6d']=np.maximum(c['hand_pregrasp_6d'],np.array(c['hand_close_6d'])+np.array([f,0,f,f,f,f])).tolist()
 return c

def audit_apple(trace):
 # Sample hand/object contact through approach and hold at 20 ms spacing.
 d=e.mj.MjData(m);obj=m.body('target').id
 flags=[];depth=0.
 for j in range(960,3280,8):
  d.qpos[:]=trace['q'][j];e.mj.mj_fwdPosition(m,d)
  mm=0.
  for co in d.contact:
   x,y=map(int,co.geom)
   if m.geom_bodyid[x]==obj:x,y=y,x
   if m.geom_bodyid[y]==obj and m.geom(x).name.startswith('revo_right_'):
    mm=max(mm,-float(co.dist)*1000)
  depth=max(depth,mm);flags.append(mm)
 flag=np.array(flags)
 def sustained(x,n):
  return any(np.all(x[i:i+n]) for i in range(len(x)-n+1)) if len(x)>=n else False
 return depth,int(sustained(flag>5,5) or sustained(flag>3,25))

def run(job):
 j,name=job;r=read(j)
 truth=np.array(json.loads(r['evaluation_truth']));est=np.array(json.loads(r['estimated_pose']))
 c=grasp(r['template'],design[name])
 if K=='002':
  g,_=b.simulate(K,c,truth,est,'G1')
  out={f:g.get(f,'') for f in ('planning_pass','executed','Y1','Y2','Y3','Y4','reason','deep_pre','self_pre')}
  out['sampled_depth_peak_mm']=g.get('depth_peak_mm','')
 else:
  cmd,why=e.plan(m,est,c)
  if cmd is None:out=dict(planning_pass=0,executed=0,Y1='',Y2='',Y3='',Y4='',reason=why)
  else:
   trace=e.simulate(m,truth,cmd,{})
   z=e.score(K,trace)
   touch=np.flatnonzero(trace['forces'][e.time>=9.2,0]>.01)
   n=np.searchsorted(e.time,9.2)+touch[0] if len(touch) else None
   ctrl=int(bool(z['place_success'] and n is not None and e.time[n]<=10+1e-10 and trace['forces'][n,1:7].sum()>.1))
   peak,bad=audit_apple(trace)
   out=dict(planning_pass=1,executed=1,Y1=z['grasp_success'],Y2=z['lift_success'],Y3=z['transport_success'],Y4=ctrl,reason=z['failure_reason'] if ctrl or not z['place_success'] else 'not_supported_before_release',sampled_depth_peak_mm=peak,deep_pre=bad)
 if not out.get('executed'):
  for f in ('Y1','Y2','Y3','Y4'):out[f]=''
 if name=='base':
  for f in ('Y2','Y3','Y4'):assert int(out[f])==int(r[f]),(j,out,r)
 # Keep all rows. Neither rejected nor dubious physics is a training negative.
 suspect=bool(int(out.get('deep_pre') or 0) or int(out.get('self_pre') or 0))
 ok=bool(out['executed'] and not suspect)
 return dict(object_id=K,scene=j,candidate=name,grasp=json.dumps(c),depth_file=f'TASK_14B_RGBD_NEW_POSES/{K}_{j}_rgbd.npz',estimated_pose=r['estimated_pose'],
             label_eligible=int(ok),train_Y2=out['Y2'] if ok else '',**out)

if __name__=='__main__':
 jobs=[(j,c) for j in range(4) for c in design]
 with Pool(4) as pool:rows=pool.map(run,jobs,chunksize=1)
 cols=list(dict.fromkeys(k for z in rows for k in z))
 with (D/f'{K}.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
 for j in range(4):
  a=[r for r in rows if r['scene']==j]
  print(K,j,len(a),sum(r['planning_pass'] for r in a),[r['train_Y2'] for r in a if r['label_eligible']],flush=True)
