from pathlib import Path
import csv,inspect
D=Path(__file__).resolve().parent
S=D.parent/'TASK_32_RGBD_POSE_PAIR/run.py'
exec(compile(S.read_text().rsplit("if __name__==",1)[0],str(S),'exec'))
def candidate(job):
 s,obs,member=job
 global c
 c=member['c']
 truth=np.array(s['pose']);est=np.array(json.loads(obs['estimate']))
 r=policy(truth,est,f"{s['id']}_{member['angle']}",'bank')
 return dict(object_id=k,scene=s['id'],band=s['band'],angle=member['angle'],family=member['family'],**r)
def diversify(ref):
 import copy
 names=('original','low','high','side_left','side_right','lighter_close','tripod')
 pool=[]
 for i,n in enumerate(names):
  c=copy.deepcopy(ref)
  if i in (1,2):c['palm_relative_pose'][2]+=(-.024 if i==1 else .024)
  if i in (3,4):
   r=b.ex.rot(-18 if i==3 else 18);p=np.array(c['palm_relative_pose'])
   c['palm_relative_pose']=[*(r@p[:3]),*b.ex.quat(r@b.ex.mat(p[3:]))]
   c['approach_direction']=(r@c['approach_direction']).tolist()
  if i==5:
   p=np.array(c['hand_pregrasp_6d']);q=np.array(c['hand_close_6d'])
   c['hand_close_6d']=(p+.80*(q-p)).tolist()
  if i==6:c['hand_close_6d'][4:6]=c['hand_pregrasp_6d'][4:6]
  pool.append(dict(angle=i,c=c,family=n))
 return pool
if __name__=='__main__':
 cache=w.p.init();b=w.p.b;ns['b']=b;w.b=b;original=b.build_xml;ns['D']=D
 arm=inspect.getsource(b.arm_plan);alt=dict(cache,capture={})
 exec(arm.replace('dest,dest-v','dest,dest-v_retreat').replace('(m,est,c,target,R,v):','(m,est,c,target,R,v,v_retreat):').replace('    V=np.gradient(Q,DT,axis=0)','    capture["Q"]=Q.copy()\n    V=np.gradient(Q,DT,axis=0)'),alt)
 old=list(csv.DictReader(open(D.parent/'TASK_32_RGBD_POSE_PAIR/PAIRED.csv')))
 bank=json.loads((D.parent/'TASK_19_GRASP_CANDIDATE_PAIR/FROZEN.json').read_text())['candidate_families']
 project={'002':'TASK_30_WAIST_APPROACH_HELDOUT','021':'TASK_31_BOTTLE_TRANSFER'}
 selection=[0,4,12,20]
 (D/'PROTOCOL.json').write_text(json.dumps(dict(objects=project,scene_ids=selection,families=['original','height ±24mm','direction ±18deg','80% closing travel','tripod with ring and pinky held open'],policy='frozen TASK32 with estimated object poses; object truth used only in execution and evaluation',goal='pilot label variation, not a test set or learned result'),indent=2))
 rows=[]
 for k,p in project.items():
  ns['k']=k;w.base=b.ex.model(k);members=diversify(bank[k]['rigid'][0]['c'])
  proto=json.loads((D.parent/p/'PROTOCOL.json').read_text())
  assert members[0]['c']==proto['grasp']
  cases=[s for s in proto['cases'] if s['id'] in selection]
  obs={int(r['scene']):r for r in old if r['mode']=='depth' and r['object_id']==k}
  with Pool(6) as pool:rr=pool.map(candidate,[(s,obs[s['id']],m) for s in cases for m in members])
  assert all((r['plan'],r['lift'],r['place'])==tuple(int(obs[r['scene']][x]) for x in ('plan','lift','place')) for r in rr if r['angle']==0),rr
  rows+=rr
 b.write(D/'CANDIDATES.csv',[dict({'pitch':'','distance_m':''},**r) if 'pitch' not in r else r for r in rows])
 summary=[]
 for k in project:
  for i in selection:
   rr=[r for r in rows if (r['object_id'],r['scene'])==(k,i)]
   a=sum(r['plan'] for r in rr);l=sum(r['lift'] for r in rr);p=sum(r['place'] for r in rr)
   summary.append(dict(object_id=k,scene=i,feasible=a,lift=l,place=p,mixed_lift=int(0<l<a),mixed_among_feasible=int(0<p<a),oracle=int(p>0),random_feasible_expected=p/a if a else 0,fixed_original=next(r['place'] for r in rr if r['angle']==0)))
 b.write(D/'SCENES.csv',summary)
 for r in summary:print(r,flush=True)
 print('totals',{x:sum(r[x] for r in summary) for x in ('feasible','lift','place','mixed_lift','mixed_among_feasible','oracle','random_feasible_expected','fixed_original')},flush=True)
