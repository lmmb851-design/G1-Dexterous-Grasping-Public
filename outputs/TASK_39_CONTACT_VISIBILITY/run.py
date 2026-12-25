from pathlib import Path
import collections,csv,json,sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'TASK_11A_REVO_BENCH'))
import run as b
M={}; cache={}
def sensor(k,i):
 if (k,i) not in cache:
  name='TASK_36_RANKING_LABEL_EXPANSION' if k=='004' else 'TASK_38_SHAPE_TRANSFER' if k=='010' else 'TASK_32_RGBD_POSE_PAIR'
  with np.load(D.parent/name/f'{k}_{i}_rgbd.npz') as z:
   dep=z['depth_m'];h,w=dep.shape;R=z['R'];t=z['t'];f=float(z['focal']);v,u=np.where(z['foreground']);z0=dep[v,u]
   q=np.c_[(u-(w-1)/2)*z0/f,((h-1)/2-v)*z0/f,-z0]@R.T+t
   cache[k,i]=dep,R,t,f,cKDTree(q)
 return cache[k,i]
def get(k):
 if k not in M:
  m=b.rig_model(k)
  jids=[int(m.joint('right_'+s+'_joint').qposadr[0]) for s in b.CHANNELS]
  pads=[m.geom('revo_right_'+name+'_touch_link_col').id for name in b.DIGITS]
  assert len(set(pads))==5
  meshes={}
  for g in pads:
   q=m.geom_dataid[g];a=m.mesh_vertadr[q];n=m.mesh_vertnum[q]
   meshes[g]=m.mesh_vert[a:a+n]
  M[k]=m,jids,pads,meshes
 return M[k]
def row(r):
 k=r['object_id'];i=int(r['scene']);m,jids,pads,meshes=get(k)
 dep,R,t,f,tree=sensor(k,i);h,w=dep.shape
 q=np.array(json.loads(r['estimate']));c=json.loads(r['pose'])
 target,rot,_=b.pose_world(q,c)
 d=b.mj.MjData(m);d.qpos[jids]=c['hand_close_6d']
 for a in range(m.neq):
  j,l=m.eq_obj1id[a],m.eq_obj2id[a]
  d.qpos[m.jnt_qposadr[j]]=np.polynomial.polynomial.polyval(d.qpos[m.jnt_qposadr[l]],m.eq_data[a,:5])
 b.mj.mj_kinematics(m,d)
 out=dict(object_id=k,scene=i,split=r.get('split','seen_short_can_diagnostic'),family=r['family'],lift=int(r['qualified_lift']),place=int(r['place']))
 for name,g in zip(b.DIGITS,pads):
  Q=(meshes[g]@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g])@rot.T+target
  delta=tree.query(Q)[0]; v=(Q-t)@R
  z=-v[:,2];ok=z>.01
  u=np.rint(f*v[:,0]/np.maximum(z,.01)+(w-1)/2).astype(int);y=np.rint((h-1)/2-f*v[:,1]/np.maximum(z,.01)).astype(int)
  ok&=(u>=0)&(u<w)&(y>=0)&(y<h)
  vis=np.zeros(len(Q),bool)
  vis[ok]=z[ok]<=dep[y[ok],u[ok]]+.008
  near=delta<=.008
  out[name+'_near_mm']=round(float(delta.min()*1000),3)
  out[name+'_visible_fraction']=round(float(vis.mean()),4)
  out[name+'_observed']=int((vis&near).any())
 out['two_sides_observed']=int(out['thumb_observed'] and any(out[n+'_observed'] for n in b.DIGITS[1:]))
 out['direct_distance_score']=-(out['thumb_near_mm']+min(out[n+'_near_mm'] for n in b.DIGITS[1:]))
 return out
if __name__=='__main__':
 rows=[]
 for folder,name in [('TASK_36_RANKING_LABEL_EXPANSION','NEW_LABELS.csv'),('TASK_38_SHAPE_TRANSFER','SHORT_CAN.csv')]:
  rows.extend(row(r) for r in csv.DictReader(open(D.parent/folder/name)) if r['plan']=='1')
 b.write(D/'PAD_OBSERVATIONS.csv',rows)
 (D/'PROTOCOL.json').write_text(json.dumps(dict(distance_mm=8,occlusion_tolerance_mm=8,source='calibrated single depth frame and FK at commanded closed shape; no true pose or force input; coverage diagnostic only'),indent=2))
 for k in ('002','021','004','010'):
  q=[r for r in rows if r['object_id']==k];print(k,len(q),[sum(r[n+'_observed'] for r in q) for n in b.DIGITS], 'opposition',sum(r['two_sides_observed'] for r in q), 'success_coverage',sum(r['two_sides_observed']*r['lift'] for r in q),sum(r['lift'] for r in q),flush=True)
 for n in ('heldout_pose','heldout_object','seen_short_can_diagnostic'):
  q=[r for r in rows if r['split']==n];g=collections.defaultdict(list)
  for r in q:g[(r['object_id'],r['scene'])].append(r)
  print(n,'direct-score-best',[(k,max(v,key=lambda x:x['direct_distance_score'])['lift']) for k,v in g.items()],flush=True)
