import csv,json,pathlib,runpy,collections
import numpy as np,joblib
D=pathlib.Path(__file__).resolve().parent;R=D.parent/'G1_FORMAL_R01'
N=runpy.run_path(str(R/'R01_FEATURES/extract_features.py'));compute=N['compute']; G=compute.__globals__
W=R/'R01_INTERNAL_TRAINING/CPU_AF/weights'; sc=joblib.load(W/'preprocessing.joblib')['base']; m=joblib.load(W/'C.joblib')
cfg=json.load(open(D/'PROTOCOL.json'));out=[]
for k in cfg['objects']:
 a=json.load(open(D/k/'SCENES.json')); rs=list(csv.DictReader(open(D/k/'RESULTS.csv')))
 assert len(rs)==sum(len(set(x['old']+x['expanded'])) for x in a) and len(rs)==len({(x['scene'],x['family']) for x in rs})
 replay={}
 for i,test in enumerate(a):
  s=test['scene']['id']; rr={r['family']:r for r in rs if r['scene']==s}
  decision=test['decision'];route=decision['family'] if decision else 'no_depth'
  assert len(test['old'])==len(test['expanded'])==7
  assert all(r['qualified_lift']=='1' for r in rr.values() if r['place']=='1')
  G['current'].clear();G['caches'].clear()
  ox={}
  if decision and any(r['plan']=='1' for r in rr.values()):
   G['current'][k,i]=N['sensor_data'](replay.get(s,D/k)/(s+'_rgbd.npz'))
   for f,r in rr.items():
    if r['plan']=='1':
     x,*_=compute({j:r[j] for j in ('object_id','scene','pose','estimate')},i,(k,i))
     ox[f]=m.decision_function(sc.transform(x[None,:]))[0]
  def pick(member):
   return max((x for x in member if x in ox),key=ox.get,default=None)
  def place(f):
   return int(rr[f]['place']) if f in rr else 0
  def lift(f):
   return int(rr[f]['qualified_lift'] or 0) if f in rr else 0
  for group in ('old','expanded'):
   ff=test[group];sel=pick(ff)
   chosen=sel
   n=sum(rr[f]['plan']=='1' for f in ff)
   out.append(dict(object=k,scene=s,pool=group,route=route,band=test['scene']['band'],plan=n,
     oracle_place=max(map(place,ff)),oracle_lift=max(map(lift,ff)),lr_pick=sel,lr_place=place(sel),lr_lift=lift(sel),
     
     route_reason=rr[route]['reason'] if route in rr else '', height=decision.get('height_m') if decision else '',width=decision.get('width_m') if decision else ''))
def write(path,a):
 with open(path,'w',newline='') as f:
  w=csv.DictWriter(f,list(a[0]));w.writeheader();w.writerows(a)
write(D/'PER_SCENE.csv',out)
def summary(keys):
 a=[r for r in out if (r['object']==keys[0] or keys[0]=='ALL') and r['pool']==keys[1]]
 d=dict(object=keys[0],pool=keys[1],scenes=len(a),**{x:sum(r[x] for r in a) for x in ('plan','oracle_place','oracle_lift','lr_place','lr_lift')},
  routes=json.dumps(collections.Counter(r['route'] for r in a)),routed_failures=json.dumps(collections.Counter(r['route_reason'] for r in a if r['route_reason'] and not r['lr_place'])))
 print(d,flush=True)
 return d
write(D/'SUMMARY.csv',[summary((k,p)) for k in ['ALL']+list(cfg['objects']) for p in ('old','expanded')])
