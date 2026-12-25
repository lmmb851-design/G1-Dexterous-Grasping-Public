from pathlib import Path
import importlib.util,collections,json
from multiprocessing import Pool
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent
S=D.parent/'TASK_26_WAIST_DYNAMIC/run.py'
ns=dict(__file__=str(S))
code=S.read_text().split("if __name__=='__main__':")[0]
assert code.count('goal=np.deg2rad(20)')==1
code=code.replace('def trial(scene,e,cmd,mode):','def trial(scene,e,cmd,mode,pitch):').replace('goal=np.deg2rad(20)','goal=np.deg2rad(pitch)').replace('abs(settle_angle-20)','abs(settle_angle-pitch)')
exec(compile(code,str(S),'exec'),ns)
w=ns['w'];k='002'
park=(('left_shoulder_pitch_link',35,'y'),('left_shoulder_roll_link',30,'x'))
def park_q(q,axis,angle):
 return (Rotation.from_quat(q,scalar_first=True)*Rotation.from_euler(axis,angle,degrees=True)).as_quat(scalar_first=True)
def build(k):
 tree=original(k)
 for name,ang,axis in park:
  elem=tree.getroot().find(f".//body[@name='{name}']")
  elem.set('quat',b.vec(park_q(np.fromstring(elem.get('quat','1 0 0 0'),sep=' '),axis,ang)))
 return tree
def plan(e,pitch):
 m=w.model(0,pitch)
 for name,ang,axis in park:
  d=m.body(name);d.quat[:]=park_q(d.quat,axis,ang)
 b.mj.mj_setConst(m,b.mj.MjData(m))
 cache['capture'].clear()
 cmd,why,_=cache['arm_plan'](m,e,c,*b.pose_world(e,c))
 gap=w.p.geomgap(m,e,cache['capture']['Q']) if cmd is not None else None
 return (None,'clearance_lt_2mm') if gap is not None and gap<2 else (cmd,why)
def case(s):
 e=np.array(s['pose']);i=s['id'];q0,why0=plan(e,0)
 def run(cmd,pitch,reason):
  if cmd is None:return dict(plan=0,lift=0,qualified=0,why=reason,waist_before_grasp_deg='',collision_during_preface='',pitch=pitch)
  b.build_xml=build
  try:r=ns['trial'](f'{i}_{pitch}',e,cmd,'from_upright',pitch)
  finally:b.build_xml=original
  return dict(plan=1,**{x:r[x] for x in ('lift','qualified','why','waist_before_grasp_deg','collision_during_preface')},pitch=pitch)
 f=run(q0,0,why0)
 if q0 is not None:a=dict(f)
 else:
  q20,why20=plan(e,20);a=run(q20,20,why20)
 out=[dict(scene=i,band=s['band'],method=n,**r) for n,r in (('fixed',f),('fallback',a))]
 print(i,s['band'],[(r['plan'],r['qualified'],r['why']) for r in out],flush=True)
 return out
if __name__=='__main__':
 cache=w.p.init();b=w.p.b;ns['b']=b;w.b=b;w.base=b.ex.model(k);original=b.build_xml;ns['D']=D
 old=json.loads((D.parent/'TASK_25_WAIST_STATIC_GATE/PROTOCOL.json').read_text())['data']
 c=old['hard']['bank'][0]['c'];ns['c']=c
 z=old['normal']['cases'][0]['pose'];ref=json.loads((D.parent/'TASK_21_CMAP_REVO_BENCH/SCENES.json').read_text())[0]['estimate'][3:]
 rng=np.random.default_rng(281219)
 cases=[]
 for i in range(24):
  j=i%12;band='normal' if i<12 else 'hard';g=j//4
  if band=='normal':
   x=[.293,.315,.337][g]+rng.uniform(-.008,.008);y=-.27+[-.022,-.008,.008,.022][j%4]+rng.uniform(-.004,.004);yaw=rng.uniform(-12,12)
  else:
   x=[.338,.348,.356][g]+rng.uniform(-.005,.005);y=[-.310,-.292,-.283][g]+rng.uniform(-.006,.006);yaw=[35,25,30][g]+[-6,-2,2,6][j%4]+rng.uniform(-1,1)
  cases.append(dict(id=i,band=band,pose=[x,y,z[2],*b.ex.quat(b.ex.rot(yaw)@b.ex.mat(ref))],yaw=float(yaw)))
 previous=[s['pose'] for dd in old.values() for s in dd['cases']]
 assert all(not any(np.allclose(s['pose'],p) for p in previous) for s in cases)
 (D/'PROTOCOL.json').write_text(json.dumps(dict(cases=cases,seed=281219,park=park,grasp=c,fallback='plan 0 first, iff no path plan 20 and start physical trajectory upright; no retries after execution',pose_source='known in simulation'),indent=2))
 with Pool(6) as pool:r=[x for a in pool.map(case,cases) for x in a]
 b.write(D/'PAIRED.csv',r)
 for band in ('normal','hard'):
  for n in ('fixed','fallback'):
   rr=[x for x in r if (x['band'],x['method'])==(band,n)]
   print(band,n,{m:sum(x[m] for x in rr) for m in ('plan','lift','qualified')},collections.Counter(x['why'] for x in rr),flush=True)
