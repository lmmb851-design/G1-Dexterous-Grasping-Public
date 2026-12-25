from pathlib import Path
import csv,sys,copy,json,math
from multiprocessing import Pool
from scipy.optimize import least_squares
from trimesh.triangles import closest_point
root=Path.cwd();out=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'outputs/TASK_11A_REVO_BENCH'))
import run as b
np,mj=b.np,b.mj
k='002'
row=next(r for r in csv.DictReader(open(b.OUT/'REPEAT.csv')) if (r['object_id'],r['scene'],r['mode'])==(k,'0','G1'))
ref=json.loads(row['reference'])
truth=np.array(json.loads(row['true_pose']))
previous=np.array(ref['hand_close_6d']);pre=np.array(ref['hand_pregrasp_6d'])
original_classes=b.classes
def allpads(m):
 c=original_classes(m);c[m.ngeom:]=np.isin(c[:m.ngeom],np.arange(2,7));return c
b.classes=allpads
baseline,_=b.simulate(k,ref,truth,truth,'bench')
b.classes=original_classes
assert baseline['Y2']==1,baseline
m=copy.copy(b.rig_model(k));target,R,_=b.pose_world(truth,ref)
m.body_pos[m.body('fixture').id]=target;m.body_quat[m.body('right_base_link').id]=b.ex.quat(R)
d=mj.MjData(m);mj.mj_setConst(m,d)
oq=m.joint('object_free').qposadr[0]
jids=[m.joint('right_'+c+'_joint').qposadr[0] for c in b.CHANNELS]
def fk(x):
 d.qpos[:3]=x[:3];d.qpos[jids]=x[3:];d.qpos[oq:oq+7]=truth
 for i in range(m.neq):
  j,l=m.eq_obj1id[i],m.eq_obj2id[i]
  d.qpos[m.jnt_qposadr[j]]=np.polynomial.polynomial.polyval(d.qpos[m.jnt_qposadr[l]],m.eq_data[i,:5])
 mj.mj_fwdPosition(m,d)
fk(np.r_[np.zeros(3),previous])
cls=original_classes(m);Q=b.ex.mat(truth[3:])
anchors=[];goals=[];report=[]
for n,digit in enumerate(b.DIGITS,2):
 if baseline[f'{digit}_pad_N']<.1:continue
 gp=np.array([baseline[f'{digit}_contact_obj_{a}_mm'] for a in 'xyz'])/1000
 pos=truth[:3]+Q@gp
 fits=[]
 for g in np.flatnonzero(cls[:m.ngeom]==n):
  mid=m.geom_dataid[g]
  if m.geom_type[g]!=mj.mjtGeom.mjGEOM_MESH or mid<0:continue
  va,vn,fa,fn=[int(getattr(m,f)[mid]) for f in ('mesh_vertadr','mesh_vertnum','mesh_faceadr','mesh_facenum')]
  tri=m.mesh_vert[va:va+vn][m.mesh_face[fa:fa+fn]]
  rr=d.geom_xmat[g].reshape(3,3);q=(pos-d.geom_xpos[g])@rr
  pts=closest_point(tri,np.tile(q,(len(tri),1)))
  ds=np.linalg.norm(pts-q,axis=1);idx=np.argmin(ds);fits.append((float(ds[idx]),int(g),pts[idx]))
 dist,g,anchor=min(fits,key=lambda f:f[0])
 anchors.append((g,anchor));goals.append(gp)
 report.append(dict(digit=digit,geom=m.geom(g).name,target_object_xyz_m=gp.tolist(),calibration_anchor_offset_mm=dist*1000))
assert len(goals)>=3 and report[0]['digit']=='thumb',report
goals=np.array(goals)
def observed(x):
 fk(x)
 return np.stack([d.geom_xpos[g]+d.geom_xmat[g].reshape(3,3)@l for g,l in anchors])
def quat(z):
 return b.ex.rot(z)
def run_trial(task):
 shift,kind,c=task
 r,_=b.simulate(k,c,truth,truth,kind)
 return dict(angle_shift_deg=shift,mode=kind,**{x:r.get(x,'') for x in ('planning_pass','Y1','Y2','Y3','Y4','full_hold2','reason','deep_any','self_any','slip_hold_mm','hold_min_mm','placement_error_mm')})
def main():
 jobs=[('baseline','bench',ref),('baseline','G1',ref)]
 candidates=[];sol=[]
 # Change contact targets by rotating around the can axis; keep wrist orientation and same simulator.
 for angle in (-8,-4,0,4,8):
  G=truth[:3]+(goals@quat(angle).T)@Q.T
  def err(x):
   return np.r_[((observed(x)-G)*1000).ravel(),x[:3]*25]
  lower=np.r_[[-.012]*3,pre];upper=np.r_[[.012]*3,b.MOTOR_LIMIT]
  # Deterministic neutral starts; previously successful six closing angles are not an initial guess.
  x0=np.r_[np.zeros(3),pre+.52*(b.MOTOR_LIMIT-pre)]
  s=least_squares(err,x0,bounds=(lower,upper),diff_step=0.001,max_nfev=150,ftol=1e-8)
  res=np.linalg.norm(observed(s.x)-G,axis=1)*1000
  base=copy.deepcopy(ref)
  base['palm_relative_pose'][:3]=(np.asarray(ref['palm_relative_pose'][:3])+Q.T@s.x[:3]).tolist()
  base['hand_close_6d']=s.x[3:].tolist()
  # One unchanged target and one small closing preload for the flexion axes. Do not move opposition.
  c=copy.deepcopy(base)
  c['hand_close_6d']=np.minimum(s.x[3:]+[.06,0,.06,.06,.06,.06],b.MOTOR_LIMIT).tolist()
  candidates.append(dict(angle_shift_deg=angle,contact_pose=base,actuation_pose=c))
  sol.append(dict(angle_shift_deg=angle,median_mm=round(float(np.median(res)),4),max_mm=round(float(res.max()),4),
                  per_finger_mm=json.dumps(dict(zip([x['digit'] for x in report],res.tolist()))),success_solver=int(s.success)))
  jobs.append((f'{angle}_fit','bench',base))
  for mode in ('bench','G1'):jobs.append((f'{angle}_preload',mode,c))
 b.write(out/'FIT.csv',sol)
 (out/'TARGETS_AND_POSES.json').write_text(json.dumps(dict(contacts=report,candidates=candidates),indent=2))
 print(report,sol,flush=True)
 with Pool(5) as p: results=p.map(run_trial,jobs)
 b.write(out/'EXECUTION.csv',results)
 for r in results:print(r,flush=True)
if __name__=='__main__':main()
