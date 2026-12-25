from pathlib import Path
from multiprocessing import Pool
import collections,copy,importlib.util,itertools,json
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('planner19',D.parent/'TASK_19_GRASP_CANDIDATE_PAIR/run.py')
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
k='002'
presets=sorted(itertools.product((0,-10,10,-20,20),(0,10,20)),key=lambda a:(abs(a[0])+abs(a[1]),abs(a[1]),a))
def model(yaw,pitch):
 m=copy.copy(base)
 for name,axis,angle,anchor in [('waist_yaw_link','z',yaw,[0,0,0]),('torso_link','y',pitch,[0,0,.019])]:
  q=m.body(name)
  assert np.allclose(q.pos,anchor) and np.allclose(q.quat,[1,0,0,0]) and q.jntnum==0,(name,q.pos,q.quat)
  q.quat[:]=Rotation.from_euler(axis,angle,degrees=True).as_quat(scalar_first=True)
 b.mj.mj_setConst(m,b.mj.MjData(m))
 b.ex.apply(m,'F1','P0')
 return m
def test(item):
 band,s=item;e=np.array(s['pose']);rows=[];chosen=None
 for y,t in presets:
  m=model(y,t);target,R,v=b.pose_world(e,c)
  pre,_=b.ex.ik(m,[target-v],R);end,_=b.ex.ik(m,[target],R)
  cache['capture'].clear();cmd,why,_=cache['arm_plan'](m,e,c,target,R,v)
  gap=p.geomgap(m,e,cache['capture']['Q']) if cmd is not None else None
  ok=gap is not None and gap>=2.
  rows.append(dict(band=band,scene=s['id'],yaw=y,pitch=t,pregrasp=int(pre is not None),endpoint=int(end is not None),plan=int(ok),gap_mm=gap,reason=why or ('ok' if ok else 'clearance_lt_2mm')))
  if ok and chosen is None:chosen=(y,t,m,cmd)
 def evaluate(name,choice,rr):
  d=dict(band=band,scene=s['id'],method=name,pregrasp=max(r['pregrasp'] for r in rr),endpoint=max(r['endpoint'] for r in rr),plan=int(choice is not None),lift=0,place=0,yaw='',pitch='',reason='no_plan')
  if choice:
   y,t,m,cmd=choice
   om=b.ex.model;op=b.arm_plan
   b.ex.model=lambda _:m;b.arm_plan=lambda *_:(cmd,'',True)
   try:r,_=b.simulate(k,c,e,e,'G1')
   finally:b.ex.model=om;b.arm_plan=op
   d.update(yaw=y,pitch=t,lift=int(r['Y2']),place=int(r['Y4'] and not (r.get('deep_any') or r.get('self_any'))),reason=r['reason'])
  return d
 fixed=evaluate('zero',chosen if chosen and chosen[:2]==(0,0) else None,rows[:1])
 all_=dict(fixed,method='preset') if chosen and chosen[:2]==(0,0) else evaluate('preset',chosen,rows)
 return (fixed,all_),rows
if __name__=='__main__':
 cache=p.init();b=p.b;base=b.ex.model(k)
 ds={band:json.loads((D.parent/n/'PRESET.json').read_text()) for band,n in [('normal','TASK_23_G1_NEW_POSE_PAIR'),('hard','TASK_23B_G1_EDGE_POSE_PAIR')]}
 c=ds['hard']['bank'][0]['c'];assert c==ds['normal']['bank'][0]['c']
 (D/'PROTOCOL.json').write_text(json.dumps(dict(presets=presets,axes='URDF yaw Z at waist_yaw_link, pitch Y at torso_link; static body transforms, not actuated waist',rules='same one seed, object poses, grasp, approach, planner, 2 mm wrist clearance; first feasible least total yaw plus pitch magnitude',data=ds),indent=2))
 with Pool(6) as pool: res=pool.map(test,[(band,s) for band,z in ds.items() for s in z['cases']])
 rows=[r for x,_ in res for r in x];b.write(D/'PAIRED.csv',rows);b.write(D/'ATTEMPTS.csv',[r for _,x in res for r in x])
 for band in ds:
  for name in ('zero','preset'):
   rr=[r for r in rows if (r['band'],r['method'])==(band,name)]
   print(band,name,{x:sum(r[x] for r in rr) for x in ('endpoint','pregrasp','plan','lift','place')},collections.Counter(r['reason'] for r in rr),collections.Counter((r['yaw'],r['pitch']) for r in rr),flush=True)
 assert [r['place'] for r in rows if r['method']=='zero']==[1]*12+[0]*12
