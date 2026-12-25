from pathlib import Path
import csv,inspect,json,importlib.util,time,collections,os
from multiprocessing import Pool
OUT=Path(__file__).resolve().parent
src=OUT.parent/'TASK_11A_REVO_BENCH'/'run.py'
spec=importlib.util.spec_from_file_location('t11a',src);b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
ex,np=b.ex,b.np
old_ik,old_plan=ex.ik,b.arm_plan
code=inspect.getsource(old_ik)
expr='q[:] = [-0.5, -0.4, 0, 0, 0, 0.1, 0]'
assert code.count(expr)==1
ns=dict(old_ik.__globals__)
exec(compile(code.replace(expr,'q[:] = initial'),'<seed_only>','exec'),ns)
new_ik=ns['ik']
env=dict(b.__dict__,last_contact={})
code=inspect.getsource(old_plan)
key="return None,'collision:'"
assert code.count(key)==1
exec(compile(code.replace(key,"last_contact.update(t_s=float(t[n]),distance_mm=float(1000*con.dist),geoms='+'.join(m.geom(int(g)).name for g in con.geom)); "+key),'<collision-only-logging>','exec'),env)
plan=env['arm_plan']
def attempt(m,est,c,target,R,v,z,scale,i,s):
 if i:
  ns['initial']=s;ex.ik=new_ik
 w=v*scale-np.array([0,0,z])
 env['last_contact'].clear()
 t=time.perf_counter()
 try:cmd,why,ik=plan(m,est,c,target,R,w)
 finally:ex.ik=old_ik
 return cmd,dict(pre_raise_mm=1000*z,approach_scale=scale,seed=i,reason=why or 'pass',ik=int(ik),planned=int(cmd is not None),ms=(time.perf_counter()-t)*1000,**env['last_contact'])
def scene(row):
 k,j=row['object_id'],row['scene']; truth,est=map(lambda f:np.array(json.loads(row[f])),['true_pose','nominal_pose'])
 c=json.loads(row['reference'])
 m=ex.model(k);ex.apply(m,'F1','P0')
 target,R,v=b.pose_world(est,c)
 lo,hi=m.jnt_range[:7].T
 s0=np.array([-.5,-.4,0,0,0,.1,0])
 rg=np.random.default_rng(11008)
 raw=[None,np.zeros(7),ex.via(np.zeros(7))[-2],(lo+hi)/2,*[s0+rg.normal(0,s,7) for s in [.25,.4,.55,.7,.9,1.1]]]
 seeds=[None,*[np.clip(s,lo+.001,hi-.001) for s in raw[1:]]]
 tries=[];picked=0
 cmd,r=attempt(m,est,c,target,R,v,0,1,0,None);tries.append(r)
 assert r['planned']==int(row['planning_pass']), (k,j,row['reason'],r)
 if not r['planned']:assert r['reason']==row['reason'],(k,j,row['reason'],r)
 baseline_plan=r['planned']
 multi_plan=baseline_plan;approach_plan=baseline_plan
 if cmd is None:
  for i,s in enumerate(seeds[1:],1):
   cmd,r=attempt(m,est,c,target,R,v,0,1,i,s);tries.append(r)
   if cmd is not None:
    multi_plan=approach_plan=1;picked=1;break
 if cmd is None:
  for up,scale in [(0.02,1),(0.04,1),(0,.72),(.02,.72),(.04,.72)]:
   for i,s in enumerate(seeds):
    cmd,r=attempt(m,est,c,target,R,v,up,scale,i,s);tries.append(r)
    if cmd is not None:
     approach_plan=1;picked=2;break
   if cmd is not None:break
 fields=('Y1','Y2','Y3','Y4','full_hold2','deep_any','self_any','reason')
 vals={f:int(row[f]) if f!='reason' and row.get(f,'') else row.get(f,'') for f in fields}
 if picked:
  b.arm_plan=lambda *_:(cmd,'',True)
  try: vals=b.simulate(k,c,truth,est,'G1')[0]
  finally:b.arm_plan=old_plan
 data=dict(object_id=k,scene=j,base_plan=baseline_plan,base_lift=int(row['Y2']),base_place=int(row['Y4']),base_reason=row['reason'],multi_plan=multi_plan,approach_plan=approach_plan,selected=picked,attempts=len(tries),total_ms=sum(t['ms'] for t in tries),**{f:vals.get(f,'') for f in fields})
 return data,[dict(object_id=k,scene=j,attempt=i,**x) for i,x in enumerate(tries)]
def run():
 rows=[r for r in csv.DictReader(src.with_name('REPEAT.csv').open()) if r['mode']=='G1']
 assert len(rows)==50 and len({(r['object_id'],r['scene']) for r in rows})==50
 results=[];tries=[]
 with Pool(8) as p:
  for out,log in p.imap_unordered(scene,rows):
   results.append(out);tries.extend(log);print(out,flush=True)
 results.sort(key=lambda r:(r['object_id'],int(r['scene'])))
 b.write(OUT/'PAIRED.csv',results);b.write(OUT/'ATTEMPTS.csv',tries)
 for k in ['all',*sorted({r['object_id'] for r in results})]:
  a=[r for r in results if k=='all' or r['object_id']==k]
  print(k,len(a),{c:sum(r[c] or 0 for r in a) for c in ('base_plan','multi_plan','approach_plan','base_lift','base_place','Y2','Y4')},collections.Counter(r['selected'] for r in a),flush=True)
if __name__=='__main__':run()
