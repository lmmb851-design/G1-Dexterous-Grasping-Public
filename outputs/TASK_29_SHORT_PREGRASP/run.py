from pathlib import Path
import csv,inspect
D=Path(__file__).resolve().parent
S28=D.parent/'TASK_28_WAIST_HELDOUT/run.py'
exec(compile(S28.read_text().rsplit("if __name__==",1)[0],str(S28),"exec"))
P=D.parent/'TASK_28_WAIST_HELDOUT'
if __name__=='__main__':
 cache=w.p.init();b=w.p.b;w.b=b;w.base=b.ex.model(k);original=b.build_xml;ns['b']=b;ns['D']=D
 # Reuse the full planner, except decouple final retreat from shortened pregrasp displacement.
 arm=inspect.getsource(b.arm_plan)
 assert arm.count('dest,dest-v')==1 and arm.count('    V=np.gradient(Q,DT,axis=0)')==1
 exec(arm.replace('dest,dest-v','dest,dest-v_retreat').replace('(m,est,c,target,R,v):','(m,est,c,target,R,v,v_retreat):').replace('    V=np.gradient(Q,DT,axis=0)','    capture["Q"]=Q.copy()\n    V=np.gradient(Q,DT,axis=0)'),cache)
 frozen=json.loads((P/'PROTOCOL.json').read_text());c=frozen['grasp'];ns['c']=c
 old={int(r['scene']):r for r in csv.DictReader(open(P/'PAIRED.csv')) if r['band']=='hard' and r['method']=='fallback'}
 jobs=[s for s in frozen['cases'] if s['id'] in old and old[s['id']]['plan']=='0']
 assert len(jobs)==8
 (D/'PROTOCOL.json').write_text(json.dumps(dict(cases=jobs,pitch_deg=20,shortened_m=[.050,.035],retreat_m=c['pregrasp_distance'],baseline='prior exact same eight scenes, 20 deg fallback ik_0',selection='first feasible; no retry after physics',unchanged='grasp endpoint, orientation, approach direction, final retreat, right hand fingers, waist strategy and parked left arm'),indent=2))
 results=[]
 for s in jobs:
  e=np.array(s['pose']);m=w.model(0,20)
  for name,ang,axis in park:
   d=m.body(name);d.quat[:]=park_q(d.quat,axis,ang)
  b.mj.mj_setConst(m,b.mj.MjData(m))
  target,R,v0=b.pose_world(e,c)
  for length in (.050,.035):
   cc=dict(c,pregrasp_distance=length);_,_,v=b.pose_world(e,cc)
   cache['capture'].clear();cmd,why,_=cache['arm_plan'](m,e,cc,target,R,v,v0)
   gap=w.p.geomgap(m,e,cache['capture']['Q']) if cmd is not None else None
   if cmd is not None and gap>=2:
    b.build_xml=build;ns['c']=cc
    try:r=ns['trial'](s['id'],e,cmd,'from_upright',20)
    finally:b.build_xml=original;ns['c']=c
    results.append(dict(scene=s['id'],distance_m=length,plan=1,lift=r['lift'],place=r['qualified'],reason=r['why'],preface_collision=r['collision_during_preface']))
    break
   results.append(dict(scene=s['id'],distance_m=length,plan=0,lift=0,place=0,reason=why or 'clearance_lt_2mm',preface_collision=''))
  print(s['id'],[r for r in results if r['scene']==s['id']],flush=True)
 b.write(D/'ATTEMPTS.csv',results)
 print({x:sum(r[x] for r in results) for x in ('plan','lift','place')},collections.Counter(r['reason'] for r in results),flush=True)
