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
from scipy.spatial import cKDTree
from scipy.stats import binomtest
import trimesh,hashlib,copy
b.ex.ik=original_ik
ANGLES=(-15,15,-30,30,-45,45)
MARGIN=.003
SEED=221953
def freeze():
 rng=np.random.default_rng(SEED)
 pairs=[]
 old=inputs('021')['cases']
 used=[np.asarray(z['pose'][:2]) for z in old]
 # TASK31 anchors span both historical operating bands; each new XY is separated from all those anchors and other new ones.
 for band in ('normal','hard'):
  anchors=[z for z in old if z['band']==band]
  assert len(anchors)==12
  for s in anchors:
   for _ in range(500):
    r=rng.uniform(.004,.009);a=rng.uniform(-np.pi,np.pi)
    xy=np.asarray(s['pose'][:2])+r*np.array([np.cos(a),np.sin(a)])
    if .22<xy[0]<.44 and -.37<xy[1]<-.19 and min(np.linalg.norm(xy-p) for p in used)>=MARGIN:break
   else:raise RuntimeError('could not freeze pair')
   used.append(xy)
   yaw_delta=float(rng.choice([-1,1])*rng.uniform(2,6))
   pose=[*xy,s['pose'][2],*b.ex.quat(b.ex.rot(yaw_delta)@b.ex.mat(s['pose'][3:]))]
   pairs.append(dict(object_id='021',scene=f"B{s['id']:02}",anchor=s['id'],band=band,pose=pose,yaw_delta=yaw_delta,min_xy_sep_to_earlier_mm=1000*float(min(np.linalg.norm(xy-p) for p in used[:-1]))))
 refs={0,2,4,6,12,14,16,18,20,22}
 for s in inputs('002')['cases']:
  if s['id'] in refs:pairs.append(dict(object_id='002',scene=f"C{s['id']:02}",anchor=s['id'],band=s['band'],pose=s['pose']))
 return dict(scope='24 new poses of the same bottle model; 10 historical can controls; single simulated head depth, original evaluator/physics; no test based retuning.',seed=SEED,angles=ANGLES,trigger='all 4 original calls rejected at pregrasp IK (ik_0); none for success, other reasons, or execution failures',selection='first valid by angle then original pitch/distance order using fixed seed; one physical attempt maximum per method; reuse equivalent baseline trace',cases=pairs)
def replay_pair(case):
 k=case['object_id'];i=case['scene'];truth=np.asarray(case['pose'])
 namespace.update(k=k,D=D)
 if k=='021':namespace['mesh_tree']=mesh_tree
 proto=inputs(k);c=proto['grasp']
 setups=((0,c['pregrasp_distance']),(20,c['pregrasp_distance']),(20,.05),(20,.035))
 outcome=[];detail=[]
 template=dict(object_id=k,scene=i,band=case['band'],localized=0,plan=0,lift=0,place=0,reason='',calls=0,plan_ms=0.,extra_calls=0,extra_ms=0.,selected_deg='',pitch_deg='',distance_mm='',trace='',center_error_mm='')
 try:e=X['estimate'](X['depth_points'](truth,i))
 except (ValueError,AssertionError) as err:
  return [dict(template,group=g,reason='localization_failed:'+str(err)) for g in ('A','B')],detail
 template.update(localized=1,center_error_mm=1000*float(np.linalg.norm(e[:3]-truth[:3])))
 w.base=b.ex.model(k)
 models={}
 for pitch in (0,20):
  m=w.model(0,pitch)
  for name,ang,axis in X['park']:
   body=m.body(name);body.quat[:]=X['park_q'](body.quat,axis,ang)
  b.mj.mj_setConst(m,b.mj.MjData(m));models[pitch]=m
 target,R,ret=b.pose_world(e,c)
 def choose(group,angles):
  for deg in angles:
   for pitch,length in setups:
    m=models[pitch];cc=dict(c,pregrasp_distance=length)
    v=b.pose_world(e,cc)[2]
    if deg: v=b.ex.rot(deg)@v
    planctx['capture'].clear();start=time.perf_counter()
    cmd,why,_=planctx['arm_plan'](m,e,cc,target,R,v,ret)
    gap=None
    if cmd is not None:
     gap=w.p.geomgap(m,e,planctx['capture']['Q'])
     if gap<2:cmd=None;why='clearance_lt_2mm'
    detail.append(dict(object_id=k,scene=i,group=group,deg=deg,pitch_deg=pitch,distance_mm=length*1000,plan=int(cmd is not None),why=why or 'ok',clearance_mm=gap,ms=1000*(time.perf_counter()-start)))
    if cmd is not None:return (deg,pitch,length,cmd,v)
 def execute(group,chosen):
  if not chosen:return dict(template,group=group,reason=detail[-1]['why'])
  deg,pitch,length,cmd,v=chosen
  cc=dict(c,pregrasp_distance=length)
  if deg: cc['approach_direction']=(b.ex.mat(e[3:]).T@(v/length)).tolist()
  N.update(k=k,c=cc)
  saved=b.build_xml;b.build_xml=X['build']
  tag=f'{i}_{group}'
  try:r=N['trial'](tag,e,cmd,'from_upright',pitch,truth)
  finally:b.build_xml=saved
  return dict(template,group=group,plan=1,lift=int(r['lift']),place=int(r['qualified']),reason=r['why'],selected_deg=deg,pitch_deg=pitch,distance_mm=length*1000,trace=f'{tag}_from_upright.npz')
 first=choose('A',[0]); n=len(detail);ms=sum(d['ms'] for d in detail)
 A=execute('A',first); A.update(calls=n,plan_ms=ms)
 if not first and n==4 and all(d['why']=='ik_0' for d in detail):
  B=execute('B',choose('B',ANGLES))
  B.update(calls=len(detail),plan_ms=sum(d['ms'] for d in detail),extra_calls=len(detail)-n,extra_ms=sum(d['ms'] for d in detail[n:]))
 else:B=dict(A,group='B')
 return [A,B],detail
if __name__=='__main__':
 protocol=freeze()
 (D/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
 (D/'PROTOCOL.sha256').write_text(hashlib.sha256((D/'PROTOCOL.json').read_bytes()).hexdigest()+'  PROTOCOL.json\n')
 mesh=trimesh.load_mesh(previous/'work/t5/assets/021.obj',process=False)
 sample,_=trimesh.sample.sample_surface(mesh,24000,seed=321219)
 mesh_tree=cKDTree(sample)
 rs=[];ds=[]
 with Pool(4) as p:
  for r,d in p.imap_unordered(replay_pair,protocol['cases']):
   rs.extend(r);ds.extend(d);a,z=r
   print(a['scene'],a['band'],tuple(a[j] for j in ('plan','lift','place')),tuple(z[j] for j in ('plan','lift','place')),z['selected_deg'],z['extra_calls'],z['reason'],flush=True)
 b.write(D/'PAIRED.csv',sorted(rs,key=lambda r:(r['object_id'],r['scene'],r['group'])))
 b.write(D/'ATTEMPTS.csv',ds)
 summary={}
 for k in ('021','002'):
  for band in ('all','normal','hard'):
   pairs={r['scene']:{z['group']:z for z in rs if z['scene']==r['scene']} for r in rs if r['object_id']==k and (band=='all' or r['band']==band)}
   n=len(pairs);stat=dict(n=n)
   assert len(rs)==68 and all(len(a)==2 for a in pairs.values())
   for f in ('plan','lift','place'):
    a=np.array([r['A'][f] for r in pairs.values()]);z=np.array([r['B'][f] for r in pairs.values()])
    gain=int(sum(z>a));loss=int(sum(a>z))
    stat[f]=[int(sum(a)),int(sum(z)),gain,loss]
   gain,loss=stat['place'][2:]
   stat['place_exact_p']=float(binomtest(gain,gain+loss).pvalue) if gain+loss else 1.
   extra=[r['B'] for r in pairs.values() if r['B']['extra_calls']]
   stat.update(triggered=len(extra),extra_calls=[r['extra_calls'] for r in extra],extra_ms=[round(r['extra_ms'],1) for r in extra])
   summary[f'{k}_{band}']=stat
 (D/'SUMMARY.json').write_text(json.dumps(summary,indent=2))
 print(json.dumps(summary),flush=True)

