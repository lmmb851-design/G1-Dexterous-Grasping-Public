from pathlib import Path
import csv,inspect
D=Path(__file__).resolve().parent
S=D.parent/'TASK_30_WAIST_APPROACH_HELDOUT/run.py'
exec(compile(S.read_text().rsplit("if __name__==",1)[0],str(S),'exec'))
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
src26=(D.parent/'TASK_26_WAIST_DYNAMIC/run.py').read_text().rsplit("if __name__==",1)[0]
src26=src26.replace('def trial(scene,e,cmd,mode):','def trial(scene,e,cmd,mode,pitch,truth):').replace('goal=np.deg2rad(20)','goal=np.deg2rad(pitch)').replace('abs(settle_angle-20)','abs(settle_angle-pitch)').replace('d.qpos[oq:oq+7]=e','d.qpos[oq:oq+7]=truth').replace('s[:,:3]-e[:3]','s[:,:3]-truth[:3]').replace('b.evaluate(k,trace,signal,pads,e,e,','b.evaluate(k,trace,signal,pads,truth,e,')
exec(compile(src26,'isolated_rgbd_trial','exec'),ns)
def depth_points(truth,tag):
 m=b.ex.model(k);d=b.ex.reset(m,truth);d.qpos[:7]=b.ex.via(np.zeros(7))[-2];b.mj.mj_forward(m,d)
 h,ww=384,512
 with b.mj.Renderer(m,height=h,width=ww) as ren:
  ren.update_scene(d,camera='head_rgbd')
  rgb=ren.render().copy();ren.enable_depth_rendering();dep=ren.render().copy()
 cid=m.camera('head_rgbd').id
 rr=d.cam_xmat[cid].reshape(3,3);tx=d.cam_xpos[cid].copy()
 f=(h/2)/np.tan(np.deg2rad(m.cam_fovy[cid]/2));vv,uu=np.indices((h,ww))
 q=np.stack(((uu-(ww-1)/2)*dep/f,((h-1)/2-vv)*dep/f,-dep),axis=-1)@rr.T+tx
 z=q[:,:,2]-b.ex.table_z
 keep=(q[:,:,0]>.21)&(q[:,:,0]<.45)&(q[:,:,1]>-.38)&(q[:,:,1]<-.18)&(z>.008)&(z<b.ex.meta[k]['dims'][2]+.020)
 labels,_=ndimage.label(keep,np.ones((3,3),int))
 hist=np.bincount(labels.ravel());hist[0]=0
 sel=labels==np.argmax(hist)
 np.savez_compressed(D/(tag+'_rgbd.npz'),rgb=rgb,depth_m=dep,foreground=sel,R=rr,t=tx,focal=f)
 if hist.max(initial=0)<120:raise ValueError('foreground_too_small')
 return q[sel]
def estimate(P):
 dims=b.ex.meta[k]['dims'];z=b.ex.table_z
 xy=P[:,:2];zz=z+dims[2]/2
 if k=='002':
  xy=P[(P[:,2]>z+.025)&(P[:,2]<z+dims[2]-.018),:2]
  if len(xy)<30:raise ValueError('too_few_side_points')
  fit=least_squares(lambda v:np.linalg.norm(xy-v,axis=1)-np.mean(dims[:2])/2,(xy.min(0)+xy.max(0))/2,bounds=([.20,-.40],[.47,-.17]),loss='soft_l1',f_scale=.003)
  return np.r_[fit.x,zz,1,0,0,0]
 # Register the known upright bottle scan, using only the observed depth points.
 P=P[::max(1,len(P)//900)]
 mid=(np.min(P[:,:2],axis=0)+np.max(P[:,:2],axis=0))/2
 def residual(v):
  pp=(P-np.r_[v[:2],zz])@b.ex.rot(np.rad2deg(v[2]))
  return mesh_tree.query(pp)[0]
 sol=[]
 for a in np.arange(-180,180,30):
  fit=least_squares(residual,np.r_[mid,np.deg2rad(a)],bounds=([.20,-.40,-4.],[.47,-.17,4.]),diff_step=1e-3,loss='soft_l1',f_scale=.003,max_nfev=50)
  sol.append(fit)
 f=min(sol,key=lambda x:x.cost)
 return np.r_[f.x[:2],zz,*b.ex.quat(b.ex.rot(np.rad2deg(f.x[2])))]
def policy(truth,e,i,mode):
 if e is None:return dict(plan=0,lift=0,place=0,reason='localization_failed')
 final={}
 for pitch,length in ((0,None),(20,None),(20,.050),(20,.035)):
  m=w.model(0,pitch)
  for name,ang,axis in park:
   d=m.body(name);d.quat[:]=park_q(d.quat,axis,ang)
  b.mj.mj_setConst(m,b.mj.MjData(m))
  target,R,v0=b.pose_world(e,c);cc=dict(c,pregrasp_distance=length) if length is not None else c
  _,_,v=b.pose_world(e,cc)
  alt['capture'].clear();cmd,why,_=alt['arm_plan'](m,e,cc,target,R,v,v0)
  if cmd is None or w.p.geomgap(m,e,alt['capture']['Q'])<2:
   final=dict(plan=0,lift=0,place=0,reason=why or 'clearance_lt_2mm');continue
  b.build_xml=build;ns['c']=cc
  try:r=ns['trial'](f'{k}_{i}_{mode}',e,cmd,'from_upright',pitch,truth)
  finally:b.build_xml=original;ns['c']=c
  return dict(plan=1,lift=r['lift'],place=r['qualified'],reason=r['why'],pitch=pitch,distance_m=cc['pregrasp_distance'])
 return final
def run(s):
 truth=np.array(s['pose']);i=s['id'];tag=f'{k}_{i}'
 try:est=estimate(depth_points(truth,tag))
 except (ValueError,AssertionError) as ex:print(tag,'localization failed',str(ex),flush=True);est=None
 variants=[('known',truth),('depth',est)]
 if k=='002':variants.append(('known_center_canonical_yaw',np.r_[truth[:3],1.,0,0,0]))
 info=[]
 for mode,pose in variants:
  err=float(np.linalg.norm(pose[:3]-truth[:3])*1000) if pose is not None else ''
  yaw=float(np.rad2deg(np.arctan2(np.sin(np.arctan2(b.ex.mat(pose[3:])[1,0],b.ex.mat(pose[3:])[0,0])-np.arctan2(b.ex.mat(truth[3:])[1,0],b.ex.mat(truth[3:])[0,0])),np.cos(np.arctan2(b.ex.mat(pose[3:])[1,0],b.ex.mat(pose[3:])[0,0])-np.arctan2(b.ex.mat(truth[3:])[1,0],b.ex.mat(truth[3:])[0,0]))))) if pose is not None else ''
  r=dict(object_id=k,scene=i,band=s['band'],mode=mode,center_err_mm=err,yaw_error_deg=yaw,estimate=json.dumps(pose.tolist()) if pose is not None else '',**policy(truth,pose,i,mode))
  info.append(r);print(tag,mode,r['place'],r['reason'],err,flush=True)
 return info
if __name__=='__main__':
 import trimesh
 cache=w.p.init();b=w.p.b;ns['b']=b;w.b=b;original=b.build_xml;ns['D']=D
 # Dynamic helper definitions refer to this parent output dir only after overwriting D above.
 arm=inspect.getsource(b.arm_plan);alt=dict(cache,capture={})
 exec(arm.replace('dest,dest-v','dest,dest-v_retreat').replace('(m,est,c,target,R,v):','(m,est,c,target,R,v,v_retreat):').replace('    V=np.gradient(Q,DT,axis=0)','    capture["Q"]=Q.copy()\n    V=np.gradient(Q,DT,axis=0)'),alt)
 projects={'002':'TASK_30_WAIST_APPROACH_HELDOUT','021':'TASK_31_BOTTLE_TRANSFER'}
 allrows=[]
 (D/'PROTOCOL.json').write_text(json.dumps(dict(ids=[0,2,4,6,12,14,16,18,20,22],objects=projects,scope='frozen subset before rendering; single object known type; simulated head depth, RGB logged only; upright model prior; can canonical yaw, bottle scan registration'),indent=2))
 for k,project in projects.items():
  pp=json.loads((D.parent/project/'PROTOCOL.json').read_text());c=pp['grasp'];ns['c']=c;ns['k']=k;w.base=b.ex.model(k)
  if k=='021':
   mesh=trimesh.load_mesh(D.parents[1]/'work/t5/assets/021.obj',process=False)
   sample,_=trimesh.sample.sample_surface(mesh,24000,seed=321219);mesh_tree=cKDTree(sample)
  cases=[s for s in pp['cases'] if s['id'] in (0,2,4,6,12,14,16,18,20,22)]
  with Pool(4) as pool:rows=[r for a in pool.map(run,cases) for r in a]
  allrows+=rows
  for mode in sorted({r['mode'] for r in rows}):
   rr=[r for r in rows if r['mode']==mode];err=[r['center_err_mm'] for r in rr if r['center_err_mm']!='']
   print('SUMMARY',k,mode,{x:sum(r[x] for r in rr) for x in ('plan','lift','place')},'valid',len(err),'median_mm',np.median(err) if err else None,'yaw_median_abs',np.median([abs(r['yaw_error_deg']) for r in rr if r['yaw_error_deg']!='']),flush=True)
 b.write(D/'PAIRED.csv',allrows)
