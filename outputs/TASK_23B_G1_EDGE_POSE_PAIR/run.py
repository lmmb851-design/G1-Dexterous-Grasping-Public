from pathlib import Path
import collections,copy,csv,importlib.util,json
from multiprocessing import Pool
import numpy as np
D=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_text())
spec=importlib.util.spec_from_file_location('planner19',D.parent/'TASK_19_GRASP_CANDIDATE_PAIR/run.py')
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
k='002'
def test(s):
 e=np.array(s['pose']); logs=[]; choice=None
 m=b.ex.model(k);b.ex.apply(m,'F1','P0')
 for i,q in enumerate(bank):
  c=q['c'];cache['capture'].clear()
  cmd,why,ik=cache['arm_plan'](m,e,c,*b.pose_world(e,c))
  gap=p.geomgap(m,e,cache['capture']['Q']) if cmd is not None else None
  ok=gap is not None and gap>=2
  logs.append(dict(scene=s['id'],angle=q['angle'],ik=int(ik),plan=int(ok),gap_mm=gap,reason=why or ('ok' if ok else 'clearance_lt_2mm')))
  if ok and choice is None:choice=(i,c,cmd)
 def execute(method,win):
  if win is None:return dict(scene=s['id'],band=s['band'],method=method,angle='',plan=0,lift=0,place_raw=0,place=0,reason=logs[0]['reason'] if method=='fixed' else 'no_candidate')
  i,c,cmd=win
  original=b.arm_plan;b.arm_plan=lambda *_:(cmd,'',True)
  try:r,_=b.simulate(k,c,e,e,'G1')
  finally:b.arm_plan=original
  flags=bool(r.get('deep_any') or r.get('self_any'))
  return dict(scene=s['id'],band=s['band'],method=method,angle=bank[i]['angle'],plan=1,lift=int(r['Y2']),place_raw=int(r['Y4']),place=int(r['Y4'] and not flags),reason=r['reason'] if not flags else r['reason']+'+physics_flag')
 fixed=execute('fixed',choice if choice and choice[0]==0 else None)
 multi=dict(fixed,method='multiple') if choice and choice[0]==0 else execute('multiple',choice)
 print(s['id'],fixed['reason'],multi['angle'],multi['reason'],flush=True)
 return (fixed,multi),logs
if __name__=='__main__':
 z=load(D.parent/'TASK_21_CMAP_REVO_BENCH/SCENES.json')[0]['estimate']
 bank=load(D.parent/'TASK_19_GRASP_CANDIDATE_PAIR/FROZEN.json')['candidate_families'][k]['rigid']
 assert [x['angle'] for x in bank]==[0,-4,4,-8,8]
 rng=np.random.default_rng(231219);cache=p.init();b=p.b;b.ex.model(k)
 cases=[]
 for i in range(12):
  # Fixed stratified offsets relative to the original center; no trial results inform the sample.
  a=i//4;x=[.338,.348,.356][a]+rng.uniform(-.005,.005)
  y=[-.310,-.292,-.283][a]+rng.uniform(-.006,.006);yaw=[35,25,30][a]+[-6,-2,2,6][i%4]+rng.uniform(-1,1)
  cases.append(dict(id=i,band=a,pose=[x,y,z[2],*b.ex.quat(b.ex.rot(yaw)@b.ex.mat(z[3:]))],yaw=yaw))
 (D/'PRESET.json').write_text(json.dumps(dict(cases=cases,bank=bank,selection='first feasible with wrist clearance >=2mm, same check both groups',input='known pose; fixed base and waist; no detector'),indent=2))
 with Pool(6) as pool: data=pool.map(test,cases)
 rows=[r for a,_ in data for r in a];b.write(D/'PAIRED.csv',rows);b.write(D/'PLANS.csv',[v for _,a in data for v in a])
 for mode in ('fixed','multiple'):
  rs=[r for r in rows if r['method']==mode]
  print(mode,len(rs),{x:sum(r[x] for r in rs) for x in ('plan','lift','place_raw','place')},dict(collections.Counter(r['reason'] for r in rs)),flush=True)
 print('first candidate rejection',dict(collections.Counter(a[0]['reason'] for _,a in data)),flush=True)
