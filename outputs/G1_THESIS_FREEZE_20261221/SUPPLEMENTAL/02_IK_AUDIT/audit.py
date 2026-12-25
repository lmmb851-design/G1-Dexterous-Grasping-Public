import csv,inspect,json,runpy,sys,time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.stats import qmc
D=Path(__file__).resolve().parent
previous=Path(sys.argv[1]).resolve()
runner=previous/'outputs/TASK_32_RGBD_POSE_PAIR/run.py'
X=runpy.run_path(str(runner))
w=X['w']; env=w.p.init(); b=w.p.b; w.b=b
namespace=X['build'].__globals__; namespace['b']=b; namespace['original']=b.build_xml
N=X['ns']; N.update(b=b,D=D)
planctx=dict(env,capture={})
arm=inspect.getsource(b.arm_plan)
exec(arm.replace('dest,dest-v','dest,dest-v_retreat').replace('(m,est,c,target,R,v):','(m,est,c,target,R,v,v_retreat):').replace('    V=np.gradient(Q,DT,axis=0)','    capture["Q"]=Q.copy()\n    V=np.gradient(Q,DT,axis=0)'),planctx)
original_ik=b.ex.ik
iksrc=inspect.getsource(original_ik)
key='q[:] = [-0.5, -0.4, 0, 0, 0, 0.1, 0]'
assert iksrc.count(key)==1
ikctx=dict(original_ik.__globals__)
exec(iksrc.replace(key,'q[:] = initial'),ikctx)
b.ex.ik=ikctx['ik']
objects={'021':'TASK_31_BOTTLE_TRANSFER','002':'TASK_30_WAIST_APPROACH_HELDOUT'}
base=np.array([-.5,-.4,0,0,0,.1,0.])
def inputs(k):
 return json.loads((previous/'outputs'/objects[k]/'PROTOCOL.json').read_text())
def setup(k):
 w.base=b.ex.model(k)
 lo,hi=w.base.jnt_range[:7].T
 local=base+qmc.Halton(7,scramble=True,seed=241219).random(12)*1.4-.7
 wide=lo+.02+qmc.Halton(7,scramble=True,seed=241220).random(12)*(hi-lo-.04)
 seeds=np.vstack((base,np.clip(local,lo+.002,hi-.002),wide))
 models={}
 for pitch in (0,20):
  m=w.model(0,pitch)
  for name,ang,axis in X['park']:
   body=m.body(name);body.quat[:]=X['park_q'](body.quat,axis,ang)
  b.mj.mj_setConst(m,b.mj.MjData(m));models[pitch]=m
 return seeds,models
def test(job):
 k,i,mode=job
 seedbank,models=setup(k)
 proto=inputs(k); c=proto['grasp']
 truth=np.asarray(next(s['pose'] for s in proto['cases'] if s['id']==i))
 rr=next(r for r in records if (r['object_id'],int(r['scene']),r['mode'])==job)
 e=np.array(json.loads(rr['estimate']))
 target,R,ret=b.pose_world(e,c)
 setups=((0,c['pregrasp_distance']),(20,c['pregrasp_distance']),(20,.05),(20,.035))
 detail=[];results=[]
 endpoint={}
 last=None
 def check(group,angle,pitch,length,seedidx):
  nonlocal last
  bench=models[pitch];ikctx['initial']=seedbank[seedidx]
  v=b.ex.rot(angle)@ret*length/c['pregrasp_distance']
  if (pitch,seedidx) not in endpoint:
   endpoint[pitch,seedidx]=int(b.ex.ik(bench,[target],R)[0] is not None)
  pre,_=b.ex.ik(bench,[target-v],R)
  gap=None
  if pre is None: cmd=None;why='ik_0'
  else:
   planctx['capture'].clear()
   cc=dict(c,pregrasp_distance=length)
   cmd,why,_=planctx['arm_plan'](bench,e,cc,target,R,v,ret)
   if cmd is not None:
    gap=w.p.geomgap(bench,e,planctx['capture']['Q'])
    if gap<2:cmd=None;why='clearance_lt_2mm'
  info=dict(object_id=k,scene=i,mode=mode,group=group,yaw_delta_deg=angle,pitch_deg=pitch,distance_mm=length*1000,seed=seedidx,pregrasp=int(pre is not None),grasp_endpoint=endpoint[pitch,seedidx],plan=int(cmd is not None),reason=why or 'ok',wrist_gap_mm=gap)
  detail.append(info)
  if cmd is not None:last=info,cmd,v,length
  return cmd is not None
 def replay(group):
  rr=dict(object_id=k,scene=i,mode=mode,group=group,plan=int(last is not None),lift=0,place=0,seed=None,yaw_delta_deg=None,reason='no_plan')
  if last is not None:
   info,cmd,v,length=last
   cc=dict(c,pregrasp_distance=length)
   # Candidate's approach vector must match the plan for execution-side scoring.
   cc['approach_direction']=(b.ex.mat(e[3:]).T@(v/length)).tolist()
   N.update(k=k,c=cc)
   saved=b.build_xml;b.build_xml=X['build']
   try:r=N['trial'](f'{k}_{i}_{mode}_{group}',e,cmd,'from_upright',info['pitch_deg'],truth)
   finally:b.build_xml=saved
   rr.update(lift=int(r['lift']),place=int(r['qualified']),seed=info['seed'],yaw_delta_deg=info['yaw_delta_deg'],reason=r['why'])
  results.append(rr)
 for pitch,length in setups:
  if check('A-original',0,pitch,length,0):break
 replay('A-original')
 if k=='002' or i==16: return results,detail
 assert last is None,results
 for pitch,length in setups:
  for seedidx in range(1,25):check('B-seeds-only',0,pitch,length,seedidx)
 # Deterministic selection from planner results, never using execution feedback.
 planned=[r for r in detail if r['group']=='B-seeds-only' and r['plan']]
 if planned:
  p=planned[0]
  check('B-selected',0,p['pitch_deg'],p['distance_mm']/1000,p['seed'])
 replay('B-seeds-only')
 # Single original seed, rotating the approach vector only; all other geometry fixed.
 last=None
 for angle in (-15,15,-30,30,-45,45):
  for pitch,length in setups:check('C-direction-only',angle,pitch,length,0)
 planned=[r for r in detail if r['group']=='C-direction-only' and r['plan']]
 if planned:
  p=planned[0]
  check('C-selected',p['yaw_delta_deg'],p['pitch_deg'],p['distance_mm']/1000,0)
 replay('C-direction-only')
 return results,detail
if __name__=='__main__':
 records=list(csv.DictReader(open(previous/'outputs/TASK_32_RGBD_POSE_PAIR/PAIRED.csv')))
 jobs=[('021',i,m) for i in (12,14) for m in ('depth','known')]+[('002',14,'depth'),('021',16,'depth')]
 (D/'PROTOCOL.json').write_text(json.dumps(dict(jobs=jobs,seed_count=25,direction_degrees=[-15,15,-30,30,-45,45],groups=['A original','B seed only with original geometry','C direction only with original seed'],input='Replayed TASK_32 depth estimates; known pose diagnostic only. Same hand, grasp endpoint, retreat vector, control, criteria and original four tilt/distance options.'),indent=2))
 all_r=[];all_a=[]
 with Pool(4) as p:
  for rr,aa in p.imap_unordered(test,jobs):
   all_r.extend(rr);all_a.extend(aa);print(json.dumps(rr),flush=True)
 b.write(D/'RESULTS.csv',sorted(all_r,key=lambda r:(r['object_id'],r['scene'],r['mode'],r['group'])))
 b.write(D/'ATTEMPTS.csv',sorted(all_a,key=lambda r:(r['object_id'],r['scene'],r['mode'],r['group'],r['yaw_delta_deg'],r['pitch_deg'],r['distance_mm'],r['seed'])))

