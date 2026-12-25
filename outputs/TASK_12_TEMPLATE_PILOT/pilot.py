import collections,copy,csv,inspect,json,sys,importlib.util
from pathlib import Path
from multiprocessing import Pool
HERE=Path(__file__).resolve().parent; BASE=HERE.parent/'TASK_11A_REVO_BENCH'
sp=importlib.util.spec_from_file_location('task11a',BASE/'run.py')
b=importlib.util.module_from_spec(sp);sp.loader.exec_module(b)
np=b.np; ex=b.ex; mj=b.mj
hist={(r['object_id'],int(r['scene'])):r for r in csv.DictReader((BASE/'REPEAT.csv').open()) if r['mode']=='G1'}
dev=(0,3,5); val=tuple(j for j in range(10) if j not in dev)
def base(k):return json.loads(hist[k,0]['reference'])
def variant(k,dz=0,tilt=0,yaw=0,depth=0,flex=0,opp=0,finger=0):
 c=base(k);p=np.array(c['palm_relative_pose']); R=ex.mat(p[3:]); a=np.array(c['approach_direction'])
 # Convert world up at the nominal object pose into object coordinates.
 T=ex.mat(np.array(json.loads(hist[k,0]['nominal_pose']))[3:])
 up=T.T@np.array([0.,0.,1.]); away=a-up*(a@up);away/=np.linalg.norm(away)
 side=np.cross(up,away)
 from scipy.spatial.transform import Rotation
 rot=Rotation.from_rotvec(np.deg2rad(yaw)*up).as_matrix()@Rotation.from_rotvec(np.deg2rad(tilt)*side).as_matrix()
 # Rotate the palm around the object-frame origin; keep nominal grasp neighborhood.
 p[:3]=rot@p[:3]+.001*(dz*up+depth*away)
 p[3:]=ex.quat(rot@R)
 c['palm_relative_pose']=p.tolist();c['approach_direction']=(rot@a).tolist()
 pre=np.array(c['hand_pregrasp_6d'])
 c['hand_close_6d']=np.clip(np.array(c['hand_close_6d'])+np.array([flex,opp,*([finger]*4)]),pre,b.MOTOR_LIMIT).tolist()
 return c
V={'008':{'base':base('008')},'004':{'base':base('004')}}
for h,a,y in [(6,0,0),(12,0,0),(18,0,0),(-3,10,0),(0,18,0),(5,12,0),(5,-12,0),(10,12,0),(10,-12,0),(5,0,-15),(5,0,15),(10,0,-25),(10,0,25),(8,12,-15),(8,-12,15),(5,0,-45),(5,0,45),(5,0,90),(5,0,-90),(5,0,180)]:
 V['008'][f'z{h}_t{a}_y{y}']=variant('008',dz=h,tilt=a,yaw=y)
for h,d,f,o,g in [(0,0,.12,0,.07),(0,0,.22,0,.10),(0,0,.10,.12,.05),(0,0,.10,-.12,.05),(0,0,-.10,.12,-.08),(0,-4,.10,0,.05),(0,4,.10,0,.05),(6,0,.10,0,.05),(-6,0,.10,0,.05),(8,4,.10,0,.05),(-8,-4,.10,0,.05),(0,0,.08,.22,0),(0,0,.1,-.22,0)]:
 V['004'][f'z{h}_d{d}_f{f}_o{o}_g{g}']=variant('004',dz=h,depth=d,flex=f,opp=o,finger=g)

# Preserve original collision/planning logic. Instrument only wrist vs table clearance.
source=inspect.getsource(b.arm_plan)
line='for con in d.contact:'
assert source.count(line)==1
bank={}
def observe(m,d):
 table=m.geom('scene_task2_table_top').id
 wrists=bank.get(m)
 if wrists is None:
  wrists=[i for i in range(m.ngeom) if m.body(int(m.geom_bodyid[i])).name.startswith('right_wrist_') and (m.geom_contype[i] or m.geom_conaffinity[i])]
  assert wrists
  bank[m]=wrists
 # Store a single signed distance over sampled phases, not a continuous guarantee.
 for i in wrists:
  q=mj.mj_geomDistance(m,d,int(i),int(table),.10,None)
  metrics[0]=min(metrics[0],q)
env=dict(b.__dict__,observe=observe)
exec(compile(source.replace(line,'observe(m,d)\n        '+line),'arm_plan_with_distance','exec'),env)
old=env['arm_plan']
def observed_plan(*a):
 bank.clear()
 return old(*a)
b.arm_plan=observed_plan
metrics=[float('inf')]
def job(arg):
 k,j,name,stage=arg
 metrics[0]=float('inf')
 hr=hist[k,j]
 if name=='base':
  r={a:hr[a] for a in ('Y2','Y3','Y4','full_hold2','executed','planning_pass','reason','slip_hold_mm','self_pre','deep_pre')}
 else:
  est=np.array(json.loads(hr['nominal_pose']));truth=np.array(json.loads(hr['true_pose']))
  r,_=b.simulate(k,V[k][name],truth,est,'G1')
 r['min_sampled_wrist_table_mm']=round(metrics[0]*1000,5) if np.isfinite(metrics[0]) else ''
 return dict(object_id=k,scene=j,variant=name,stage=stage,**r)
def flag(r,f):return int(r.get(f) or 0)
def good(r,f):return flag(r,f) and not (flag(r,'self_pre') or flag(r,'deep_pre'))
def rank(k,rs):
 pts=lambda f: sum(good(r,f) for r in rs)
 bins={f:pts(f) for f in ('planning_pass','Y2','full_hold2','Y3','Y4')}
 min_clear=min((float(r['min_sampled_wrist_table_mm']) for r in rs if flag(r,'planning_pass') and r['min_sampled_wrist_table_mm']!=''),default=-1e9)
 if k=='008':return (bins['Y2'],bins['planning_pass'],bins['full_hold2'],bins['Y3'],min_clear)
 return (bins['full_hold2'],bins['Y2'],bins['Y3'],bins['Y4'],bins['planning_pass'])
def main():
 (HERE/'CANDIDATES.json').write_text(json.dumps(dict(development=dev,holdout=val,templates=V),indent=2))
 for k in V:ex.model(k)
 with Pool(8) as pool:
  jobs=[(k,j,s,'dev') for k in V for s in V[k] for j in dev]
  a=list(pool.imap(job,jobs,chunksize=2))
  b.write(HERE/'DEVELOPMENT.csv',a)
  sel={};ranked={}
  for k in V:
   by={s:[r for r in a if r['object_id']==k and r['variant']==s] for s in V[k]}
   # At most one revised template per object, selected solely on development rows;
   # no new replay if it does not improve the development endpoint.
   choices=sorted((s for s in V[k] if s!='base'),key=lambda s:rank(k,by[s]),reverse=True)
   sel[k]=choices[0] if rank(k,by[choices[0]])[:4]>rank(k,by['base'])[:4] else None
   ranked[k]={s:rank(k,by[s]) for s in ('base',*choices)}
   print('development',k,'selected',sel[k],list(ranked[k].items())[:5],flush=True)
  (HERE/'FROZEN_SELECTION.json').write_text(json.dumps(sel,indent=2))
  test=list(pool.imap(job,[(k,j,s,'holdout') for k in V for j in val for s in ('base',sel[k]) if s is not None]))
  b.write(HERE/'HOLDOUT.csv',test)
  for k in V:
   for s in ('base',sel[k]):
    if s is None:continue
    rs=[r for r in test if r['object_id']==k and r['variant']==s]
    print('held-out',k,s,len(rs),{f:sum(good(r,f) for r in rs) for f in ('planning_pass','Y2','full_hold2','Y3','Y4')},flush=True)
 print('COMPLETE',len(a),len(test),flush=True)
if __name__=='__main__':main()
