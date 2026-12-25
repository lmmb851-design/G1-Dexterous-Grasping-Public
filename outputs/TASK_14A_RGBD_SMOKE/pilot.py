import csv,importlib.util,json,os,sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy import ndimage
O=Path(__file__).resolve().parent
R=O.parents[1]
stage=sys.argv[1]
assert stage in ('002','013')
if stage=='002':
 src=R/'outputs/TASK_11A_REVO_BENCH/run.py';s=importlib.util.spec_from_file_location('t11a',src)
 b=importlib.util.module_from_spec(s);s.loader.exec_module(b);mj=b.mj
with (R/'outputs/TASK_11A_REVO_BENCH/REPEAT.csv').open() as f:
 can=next(r for r in csv.DictReader(f) if (r['object_id'],r['scene'],r['mode'])==('002','0','G1'))
if stage=='002':
 k='002'; initial=np.array(json.loads(can['true_pose'])); known=np.array(json.loads(can['nominal_pose']))
 ref=json.loads(can['reference']);m=b.ex.model(k);b.ex.apply(m,'F1','P0'); d=b.ex.reset(m,initial);z0=b.ex.table_z;dims=b.ex.meta[k]['dims']
 d.qpos[:7]=b.ex.via(np.zeros(7))[-2];mj.mj_forward(m,d)
 def replay(e):
  rr,_=b.simulate(k,ref,initial,e,'G1')
  return {a:rr.get(f,'') for a,f in [('plan','planning_pass'),('reason','reason'),('Y1','Y1'),('Y2','Y2'),('Y3','Y3'),('Y4','Y4'),('lift_mm','max_lift_clearance_mm'),('hold_slip_mm','slip_hold_mm'),('placement_error_mm','placement_error_mm')]}
else:
 k='013';p=R/'outputs/TASK_01_FEASIBILITY';os.chdir(p);sys.path.insert(0,str(p))
 import execute as e
 mj=e.mj
 with (p/'ORACLE.csv').open() as f:
  old=next(r for r in csv.DictReader(f) if r['trial_id']=='013_0_0_0')
 initial=np.array(json.loads(old['ground_truth_object_pose']));known=initial.copy()
 ref={x:json.loads(old[x]) for x in ('palm_relative_pose','approach_direction','pregrasp_distance','hand_pregrasp_6d','hand_close_6d')}
 m=e.model(k);d=e.reset(m,initial);dims=e.meta[k]['dims'];z0=e.table_z
 cmd,why=e.plan(m,known,ref);assert cmd is not None
 d.qpos[:7]=cmd[0][0];mj.mj_forward(m,d)
 def replay(est):
  cmd,why=e.plan(m,est,ref)
  if cmd is None:return dict(plan=0,reason=why,Y1=0,Y2=0,Y3=0,Y4=0)
  log={}; trace=e.simulate(m,initial,cmd,log);r=e.score(k,trace)
  fi=np.flatnonzero(trace['forces'][e.time>=9.2,0]>.01)
  n=np.searchsorted(e.time,9.2)+fi[0] if len(fi) else None
  ctrl=bool(r['place_success'] and n is not None and e.time[n]<=10+1e-10 and trace['forces'][n,1:7].sum()>.1)
  return dict(plan=1,reason=r['failure_reason'] if ctrl or not r['place_success'] else 'not_supported_before_release',Y1=r['grasp_success'],Y2=r['lift_success'],Y3=r['transport_success'],Y4=int(ctrl),lift_mm=r['air_min_mm'],hold_slip_mm=r['hold_slip_mm'],placement_error_mm=r['error_mm'])
def localize():
 h,w=384,512
 with mj.Renderer(m,height=h,width=w) as ren:
  ren.update_scene(d,camera='head_rgbd')
  rgb=ren.render().copy()
  ren.enable_depth_rendering();depth=ren.render().copy()
 cid=m.camera('head_rgbd').id
 cam_R=d.cam_xmat[cid].reshape(3,3);cam_x=d.cam_xpos[cid].copy()
 fy=(h/2)/np.tan(np.deg2rad(m.cam_fovy[cid]/2)); vv,uu=np.indices((h,w))
 xyz=np.stack(((uu-(w-1)/2)*depth/fy,((h-1)/2-vv)*depth/fy,-depth),axis=-1)@cam_R.T+cam_x
 # Only depth, camera calibration, tabletop plane and a fixed one-object workspace.
 # No object IDs, instance mask, true pose or mesh pixels in localization.
 q=xyz; hq=q[:,:,2]-z0
 keep=(q[:,:,0]>.21)&(q[:,:,0]<.45)&(q[:,:,1]>-.38)&(q[:,:,1]<-.18)&(hq>.008)&(hq<.160)
 labels,n=ndimage.label(keep,np.ones((3,3),int))
 counts=np.bincount(labels.ravel());counts[0]=0
 if counts.max(initial=0)<120:raise ValueError('depth foreground too small')
 selected=labels==np.argmax(counts);P=q[selected]
 radius=float(np.mean(dims[:2])/2);pz=z0+dims[2]/2
 xy=P[:,:2]
 if k=='002':
  xy=P[(P[:,2]>z0+.025)&(P[:,2]<z0+dims[2]-.018),:2]
  def residual(x):return np.linalg.norm(xy-x,axis=1)-radius
 else:
  def residual(x):return np.linalg.norm(P-np.r_[x,pz],axis=1)-radius
 guess=(xy.min(0)+xy.max(0))/2
 fit=least_squares(residual,guess,bounds=([.20,-.40],[.47,-.17]),loss='soft_l1',f_scale=.003)
 assert fit.success and np.isfinite(fit.x).all()
 est=np.r_[fit.x,pz,1.,0.,0.,0.]
 np.savez_compressed(O/f'{k}_rgbd.npz',rgb=rgb,depth_m=depth,foreground=selected,camera_world_R=cam_R,camera_world_t=cam_x,focal_px=fy)
 return est,dict(foreground_points=len(P),median_fit_resid_mm=1000*np.median(abs(fit.fun)),height_prior_mm=dims[2]*1000)
vis,stats=localize()
out=[]
for label,est in [('known',known),('depth',vis)]:
 a=replay(est)
 out.append(dict(object_id=k,group=label,scene=0,estimated_pose=json.dumps(est.tolist()),evaluation_truth=json.dumps(initial.tolist()),estimated_center_error_mm=1000*np.linalg.norm(est[:3]-initial[:3]),template=json.dumps(ref),**stats,**a))
 print(k,label,out[-1]['estimated_center_error_mm'],a,flush=True)
assert out[0]['Y4']==1, 'Historical paired baseline must replay successfully'
with (O/f'{k}.csv').open('w',newline='') as f:
 cols=list(dict.fromkeys(k for row in out for k in row));w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(out)
