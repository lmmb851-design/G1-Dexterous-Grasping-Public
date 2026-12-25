import csv,json,sys,importlib.util
from pathlib import Path
from scipy.spatial.transform import Rotation as Rot,Slerp
D=Path(__file__).resolve().parent
def load(name,f):
 s=importlib.util.spec_from_file_location(name,f);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
p=load('pilot12',D.parent/'TASK_12_TEMPLATE_PILOT'/'pilot.py')
b=p.b; ex=b.ex; mj=b.mj; np=b.np
k='008'
cs=dict(p.V[k])
for z,y,d in [(z,y,d) for z in (2,8) for y in (-60,-30,30,60,120) for d in (-4,4)]:
 cs[f'wide_z{z}_y{y}_depth{d}']=p.variant(k,dz=z,yaw=y,depth=d)
def pose(m,d,q):
 d.qpos[:7]=q
 mj.mj_kinematics(m,d);mj.mj_comPos(m,d)
 state=d.body('right_base_link');return state.xpos.copy(),state.xmat.reshape(3,3).copy()
def solve(m,d,seed,t,R):
 q=np.array(seed,copy=True);lo,hi=m.jnt_range[:7].T
 jac=np.zeros((6,m.nv))
 for it in range(90):
  a,B=pose(m,d,q)
  err=np.r_[t-a,Rot.from_matrix(R@B.T).as_rotvec()]
  if np.linalg.norm(err)<8e-5:return q
  mj.mj_jacBody(m,d,jac[:3],jac[3:],m.body('right_base_link').id)
  j=jac[:,:7];u=j.T@np.linalg.solve(j@j.T+1.5e-4*np.eye(6),err)
  q=np.clip(q+u/max(1,np.max(abs(u))/.28),lo+.001,hi-.001)
 return None
def line(m,d,q,t0,t1,R,n=8):
 path=[q.copy()]
 for a in np.linspace(0,1,n+1)[1:]:
  x=solve(m,d,path[-1],t0+(t1-t0)*a,R)
  if x is None or np.max(abs(x-path[-1]))>.18:return None
  path.append(x)
 return np.array(path)
def polys(Q):
 ret=[]
 for a,bq in zip(Q[:-1],Q[1:]):
  n=max(1,int(np.ceil(max(abs(bq-a))/.025)))
  ret.extend(np.linspace(a,bq,n+1)[:-1])
 return np.array([*ret,Q[-1]])
def check(m,d,Q,h,allow_target=False):
 obj=m.body('target').id
 W=[m.geom(i).id for i in range(m.ngeom) if m.body(int(m.geom_bodyid[i])).name.startswith('right_wrist_') and (m.geom_contype[i] or m.geom_conaffinity[i])]
 assert W
 tbl=m.geom('scene_task2_table_top').id
 near=.10
 for q in Q:
  d.qpos[:7]=q
  d.qpos[7:18]=0
  for i,pos in enumerate(h):
   jid=int(m.actuator_trnid[i,0]);d.qpos[m.jnt_qposadr[jid]]=pos
  for i in range(m.neq):
   a,bb=int(m.eq_obj1id[i]),int(m.eq_obj2id[i])
   d.qpos[m.jnt_qposadr[a]]=m.eq_data[i,1]*d.qpos[m.jnt_qposadr[bb]]
  mj.mj_fwdPosition(m,d)
  for con in d.contact:
   if con.dist>=-1e-7:continue
   g=list(map(int,con.geom)); bo=[int(m.geom_bodyid[i]) for i in g]
   if obj in bo and tbl in g:continue
   other=g[1-bo.index(obj)] if obj in bo else -1
   if allow_target and other>=0 and m.geom(other).name.startswith('revo_right_') and 'base' not in m.geom(other).name:continue
   return '+'.join(m.body(x).name for x in bo),near
  near=min(near,*(mj.mj_geomDistance(m,d,w,tbl,.10,None) for w in W))
 return ('wrist_clearance_below_1mm' if near<.001 else ''),near
def simulate_only_lift(c,qapproach,qinsert,qup,est,truth):
 T=b.TIME; Q=np.tile(qapproach[0],(b.N,1))
 def stage(lo,hi,X):
  s=np.flatnonzero((T>=lo)&(T<hi))
  ti=b.sm((T[s]-lo)/(hi-lo))*(len(X)-1)
  for i in range(7):Q[s,i]=np.interp(ti,np.arange(len(X)),X[:,i])
 stage(0,1.85,qapproach)
 stage(1.85,2.4,qinsert)
 Q[(T>=2.4)&(T<6.3)]=qinsert[-1]
 stage(6.3,7.3,qup)
 Q[T>=7.3]=qup[-1]
 # Same fingers and evaluation windows; stop the arm after lift.
 old=b.arm_plan
 def cmd(m,*_):
  velocity=np.gradient(Q,b.DT,axis=0)
  return Q-velocity*m.actuator_biasprm[6:,2]/m.actuator_gainprm[6:,0],'',True
 b.arm_plan=cmd
 try:r,_=b.simulate(k,c,truth,est,'G1')
 finally:b.arm_plan=old
 # Y3/Y4 are deliberately not performed. Overall reason from 11A would say lost_in_transit.
 return {f:r.get(f,'') for f in ('Y1','Y2','full_hold2','reason','first_hit_pair','slip_hold_mm','hold_min_mm','max_lift_clearance_mm','hold_pos_error_mm','hold_rot_error_deg','self_pre','deep_pre','min_opposition_N')}
def run_scene(j,n_physics=4):
 g=p.hist[k,j]; est=np.array(json.loads(g['nominal_pose'])); truth=np.array(json.loads(g['true_pose']))
 m=ex.model(k);ex.apply(m,'F1','P0'); home=ex.via(np.zeros(7))[-2]; rng=np.random.default_rng(1238+j)
 dev=np.array([-.5,-.4,0,0,0,.1,0]); seeds=[home,dev,*[dev+rng.normal(0,.6,7) for _ in range(4)]]
 rows=[]; trials=[]; used=0
 for label,c in cs.items():
  T,R,v=b.pose_world(est,c);v=v/np.linalg.norm(v)*.020
  h=np.array(c['hand_pregrasp_6d'])
  pre=T-v; d=ex.reset(m,est); up=np.array([0.,0.,.05])
  result=None
  for seed in seeds:
   qg=solve(m,d,seed,T,R)
   if qg is None:continue
   if result is None:result=dict(endpoint_IK=1)
   reason, dist=check(m,d,[qg],h,True)
   if reason:result['endpoint_reason']=reason;continue
   result.update(endpoint_clear=1,endpoint_clear_mm=1000*dist,endpoint_reason='')
   qi=line(m,d,qg,T,pre,R);qu=line(m,d,qg,T,T+up,R,10)
   if qi is None or qu is None:result['common_reason']='ik_insertion_or_lift';continue
   why=min([(check(m,d,polys(qi),h,True)[0],),(check(m,d,polys(qu),h,True)[0],)],key=lambda x:not bool(x[0]))[0]
   if why:result['common_reason']=why;continue
   result.update(common_clear=1,common_reason='')
   direct=polys([home,qi[-1]]);dr,dd=check(m,d,direct,np.zeros(6))
   ph,Rh=pose(m,d,home)
   staged=None;sr='waypoint_ik';sd=''
   for z in (.06,.10):
    qh=solve(m,d,home,ph+[0,0,z],Rh)
    qa=solve(m,d,qi[-1],pre+[0,0,z],R)
    if qa is None or qh is None:continue
    drop=line(m,d,qa,pre+[0,0,z],pre,R,10)
    if drop is None or np.max(abs(drop[-1]-qi[-1]))>.12:sr='descending_branch';continue
    st=polys([home,qh,*polys([qh,qa])[1:],*drop[1:],qi[-1]])
    sr,sd=check(m,d,st,np.zeros(6))
    if not sr:staged=st;break
   result.update(direct_reason=dr,staged_reason=sr,direct_pass=int(not dr),staged_pass=int(staged is not None),direct_wrist_mm=1000*dd,staged_wrist_mm=1000*sd if sd!='' else '')
   if (not dr or staged is not None) and used<n_physics:
    used+=1
    for method,Q in [('direct',direct if not dr else None),('staged',staged)]:
     if Q is None:continue
     rr=simulate_only_lift(c,Q,qi[::-1],qu,est,truth)
     trials.append(dict(scene=j,candidate=label,method=method,**rr))
   # First endpoint/end-to-end usable branch accepted consistently for both methods.
   if not dr or staged is not None:break
  rows.append(dict(scene=j,candidate=label,**(result or {'endpoint_IK':0})))
 b.write(D/f'PLAN_{j}.csv',rows)
 if trials:b.write(D/f'LIFT_{j}.csv',trials)
 print('SCENE',j,*[sum(int(r.get(f) or 0) for r in rows) for f in ('endpoint_IK','endpoint_clear','common_clear','direct_pass','staged_pass')],[(r['candidate'],r['method'],r['Y2']) for r in trials],flush=True)
if __name__=='__main__':
 (D/'CANDIDATES.json').write_text(json.dumps(cs,indent=2))
 for j in (0,7):run_scene(j)
 print('COMPLETE',flush=True)
