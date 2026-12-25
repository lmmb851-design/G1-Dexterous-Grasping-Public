from pathlib import Path
import csv,inspect
D=Path(__file__).resolve().parent
S28=D.parent/'TASK_28_WAIST_HELDOUT/run.py'
src=S28.read_text()
exec(compile(src.rsplit("if __name__==",1)[0],str(S28),'exec'))
plan28=plan
def case(s):
 e=np.array(s['pose']);i=s['id'];audit=[]
 def tryplan(pitch,length=None):
  if length is None:cmd,reason=plan28(e,pitch);cc=c
  else:
   m=w.model(0,pitch)
   for name,ang,axis in park:
    d=m.body(name);d.quat[:]=park_q(d.quat,axis,ang)
   b.mj.mj_setConst(m,b.mj.MjData(m))
   target,R,v0=b.pose_world(e,c)
   cc=dict(c,pregrasp_distance=length);_,_,v=b.pose_world(e,cc)
   alt['capture'].clear();cmd,reason,_=alt['arm_plan'](m,e,cc,target,R,v,v0)
   if cmd is not None and w.p.geomgap(m,e,alt['capture']['Q'])<2:cmd=None;reason='clearance_lt_2mm'
  audit.append(dict(scene=i,pitch=pitch,distance_m=cc['pregrasp_distance'],plan=int(cmd is not None),why=reason or 'ok'))
  return cmd,reason,cc
 def run(pitch,cmd,why,cc):
  if cmd is None:return dict(plan=0,lift=0,qualified=0,why=why,pitch=pitch,distance_m=cc['pregrasp_distance'])
  b.build_xml=build;ns['c']=cc
  try:r=ns['trial'](f'{i}_{pitch}_{cc["pregrasp_distance"]:.4f}',e,cmd,'from_upright',pitch)
  finally:b.build_xml=original;ns['c']=c
  return dict(plan=1,pitch=pitch,distance_m=cc['pregrasp_distance'],**{x:r[x] for x in ('lift','qualified','why','collision_during_preface')})
 z=tryplan(0);a=run(0,*z)
 if a['plan']:bb=cc=dict(a)
 else:
  tilt=tryplan(20);bb=run(20,*tilt);cc=dict(bb)
  if not bb['plan']:
   for length in (.050,.035):
    x=tryplan(20,length)
    if x[0] is not None:cc=run(20,*x);break
 row=[dict({'collision_during_preface':''},scene=i,band=s['band'],method=n,**{k:v for k,v in r.items() if k!='collision_during_preface'}) | {'collision_during_preface':r.get('collision_during_preface','')} for n,r in zip(('fixed','waist','waist_short'),(a,bb,cc))]
 return row,audit
if __name__=='__main__':
 k="021";ns["k"]=k
 cache=w.p.init();b=w.p.b;ns['b']=b;w.b=b;w.base=b.ex.model(k);original=b.build_xml;ns['D']=D
 arm=inspect.getsource(b.arm_plan);alt=dict(cache,capture={})
 assert arm.count('dest,dest-v')==1
 exec(arm.replace('dest,dest-v','dest,dest-v_retreat').replace('(m,est,c,target,R,v):','(m,est,c,target,R,v,v_retreat):').replace('    V=np.gradient(Q,DT,axis=0)','    capture["Q"]=Q.copy()\n    V=np.gradient(Q,DT,axis=0)'),alt)
 p28=json.loads((D.parent/'TASK_28_WAIST_HELDOUT/PROTOCOL.json').read_text())
 old=json.loads((D.parent/'TASK_25_WAIST_STATIC_GATE/PROTOCOL.json').read_text())['data']
 c=json.loads((D.parent/'TASK_19_GRASP_CANDIDATE_PAIR/FROZEN.json').read_text())['candidate_families'][k]['rigid'][0]['c'];ns['c']=c
 q=next(r for r in csv.DictReader((D.parent/'TASK_11A_REVO_BENCH/REPEAT.csv').open()) if (r['object_id'],r['scene'],r['mode'])==(k,'0','G1'))
 ref=json.loads(q['nominal_pose'])
 rng=np.random.default_rng(301219);cases=[]
 for i in range(24):
  j=i%12;band='normal' if i<12 else 'hard';g=j//4
  if band=='normal':
   x=[.293,.315,.337][g]+rng.uniform(-.008,.008);y=-.27+[-.022,-.008,.008,.022][j%4]+rng.uniform(-.004,.004);yaw=rng.uniform(-12,12)
  else:
   x=[.338,.348,.356][g]+rng.uniform(-.005,.005);y=[-.310,-.292,-.283][g]+rng.uniform(-.006,.006);yaw=[35,25,30][g]+[-6,-2,2,6][j%4]+rng.uniform(-1,1)
  cases.append(dict(id=i,band=band,pose=[x,y,ref[2],*b.ex.quat(b.ex.rot(yaw)@b.ex.mat(ref[3:]))],yaw=float(yaw)))
 previous=[s['pose'] for dd in old.values() for s in dd['cases']]+[s['pose'] for s in p28['cases']]
 assert all(not any(np.allclose(s['pose'],p) for p in previous) for s in cases)
 protocol=dict(object_id=k,object_template='TASK19 frozen 021',cases=cases,seed=301219,park=park,grasp=c,methods=['fixed zero at original distance','then 20 degrees if no plan','then 50 mm and 35 mm at 20 degrees if still no plan'],rules='same frozen order; one physical attempt; after execution failure no retry; original final retreat for all; same qualified criterion')
 (D/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
 with Pool(6) as pool: a=pool.map(case,cases)
 r=[x for aa,_ in a for x in aa];b.write(D/'PAIRED.csv',r);b.write(D/'ATTEMPTS.csv',[x for _,aa in a for x in aa])
 for band in ('normal','hard'):
  for n in ('fixed','waist','waist_short'):
   rr=[x for x in r if (x['band'],x['method'])==(band,n)]
   print(band,n,{m:sum(x[m] for x in rr) for m in ('plan','lift','qualified')},collections.Counter(x['why'] for x in rr),flush=True)
 print('changed cases',[(i,[x['qualified'] for x in row]) for i,(row,_) in enumerate(a) if len({x['qualified'] for x in row})>1],flush=True)
