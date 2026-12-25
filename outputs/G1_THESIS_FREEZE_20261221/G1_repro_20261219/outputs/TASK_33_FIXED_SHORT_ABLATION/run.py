from pathlib import Path
import csv,inspect
D=Path(__file__).resolve().parent
S=D.parent/'TASK_32_RGBD_POSE_PAIR/run.py'
code=S.read_text().rsplit("if __name__==",1)[0]
assert code.count('((0,None),(20,None),(20,.050),(20,.035))')==1
code=code.replace('((0,None),(20,None),(20,.050),(20,.035))','((0,.050),(0,.035))')
exec(compile(code,str(S),'exec'))
def test(item):
 s,r=item
 if int(r['plan']):
  q=dict(plan=int(r['plan']),lift=int(r['lift']),place=int(r['qualified']),reason=r['why'],pitch=0,distance_m=c['pregrasp_distance'])
 else:
  truth=np.array(s['pose'])
  q=policy(truth,truth,s['id'],'fixed_short')
 return dict(object_id=k,scene=s['id'],band=s['band'],method='fixed_short',reused_identical_baseline=int(r['plan']),**q)
if __name__=='__main__':
 cache=w.p.init();b=w.p.b;ns['b']=b;w.b=b;original=b.build_xml;ns['D']=D
 arm=inspect.getsource(b.arm_plan);alt=dict(cache,capture={})
 exec(arm.replace('dest,dest-v','dest,dest-v_retreat').replace('(m,est,c,target,R,v):','(m,est,c,target,R,v,v_retreat):').replace('    V=np.gradient(Q,DT,axis=0)','    capture["Q"]=Q.copy()\n    V=np.gradient(Q,DT,axis=0)'),alt)
 projects={'002':'TASK_30_WAIST_APPROACH_HELDOUT','021':'TASK_31_BOTTLE_TRANSFER'}
 allrows=[];summary=[]
 (D/'PROTOCOL.json').write_text(json.dumps(dict(objects=projects,added_group='waist 0 deg throughout; original distance then 50 mm then 35 mm if no plan; original final retreat; stop after execution',same_plan='reuse identical deterministic fixed-waist run when it already had a plan'),indent=2))
 for k,project in projects.items():
  folder=D.parent/project
  pp=json.loads((folder/'PROTOCOL.json').read_text());c=pp['grasp'];ns['c']=c;ns['k']=k;w.base=b.ex.model(k)
  rr=list(csv.DictReader(open(folder/'PAIRED.csv')));fixed={int(r['scene']):r for r in rr if r['method']=='fixed'}
  assert len(fixed)==len(pp['cases'])==24
  with Pool(6) as pool:new=pool.map(test,[(s,fixed[s['id']]) for s in pp['cases']])
  allrows+=new
  for r in rr:
   allrows.append(dict(object_id=k,scene=int(r['scene']),band=r['band'],method=r['method'],reused_identical_baseline='',plan=int(r['plan']),lift=int(r['lift']),place=int(r['qualified']),reason=r['why'],pitch=r['pitch'],distance_m=r['distance_m']))
 for obj in ('002','021','all'):
  for band in ('normal','hard','all'):
   for method in ('fixed','waist','fixed_short','waist_short'):
    z=[r for r in allrows if (obj=='all' or r['object_id']==obj) and (band=='all' or r['band']==band) and r['method']==method]
    s=dict(object_id=obj,band=band,method=method,n=len(z),**{x:sum(r[x] for r in z) for x in ('plan','lift','place')})
    summary.append(s)
    if band!='normal':print(s,flush=True)
 b.write(D/'FOUR_WAY_PAIRED.csv',allrows);b.write(D/'SUMMARY.csv',summary)
 assert len(allrows)==192
 for k in projects:
  for m in ('fixed','waist','fixed_short','waist_short'):
   a=[r for r in allrows if (r['object_id'],r['method'])==(k,m)]
   assert {r['scene'] for r in a}==set(range(24))
