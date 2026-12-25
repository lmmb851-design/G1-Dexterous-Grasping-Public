from pathlib import Path
import sys,os,csv,json,hashlib,collections
ROOT=Path.cwd()
OUT=Path(__file__).resolve().parent
O=ROOT/'outputs'
V=O/'TASK_05_FINAL_PILOT'
W=ROOT/'work/t5'
BASE=ROOT/'work/TASK_05_PRIMARY_TAKEOVER'
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def write(path,rows):
 with path.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
OBJECTS=('002','004','021') # TASK_11A held-constant object groups with at least 5/10 controlled placement
def predict():
 pilot=O/'TASK_15B_POINTNET_PILOT/run.py'
 old=pilot.read_text()
 env={'__file__':str(pilot)}
 exec(compile(old[:old.index('pred=[]; chosen=')],str(pilot),'exec'),env)
 np,Rotation,StandardScaler,LogisticRegression=(env[k] for k in ('np','Rotation','StandardScaler','LogisticRegression'))
 names=env['allnames'];assert len(names)==39
 rs=sorted([r for r in read(V/'candidates.csv') if r['object_id'] in OBJECTS and r['pool']=='True'],key=lambda r:(r['object_id'],int(r['scene']),float(r['angle']),r['candidate']))
 assert not set(OBJECTS)&set(env['objects'])
 n=len(env['Y']);groups=collections.defaultdict(list)
 xs=[];cs=[];us=[];d={}
 for i,r in enumerate(rs):
  key=r['object_id'],int(r['scene']);groups[key].append(i)
  if key not in d:
   with np.load(W/r['observation']) as z:d[key]=(z['cloud'],z['center'])
  p,_=d[key];assert p.shape==(1024,3)
  q=p.astype(float);pose=np.array(json.loads(r['palm_relative_pose']))
  R=Rotation.from_quat(pose[[4,5,6,3]]).as_matrix()
  fields=dict(extent=np.ptp(q,axis=0),mean=q.mean(0),sd=q.std(0),eigen=np.linalg.eigvalsh(np.cov(q.T)),p10=np.quantile(q,.1,axis=0),p90=np.quantile(q,.9,axis=0),palm=pose[:3],rotation=R[:,:2].T.ravel(),pre=json.loads(r['hand_pregrasp_6d']),close=json.loads(r['hand_close_6d']))
  x={k+str(j):v for k,vals in fields.items() for j,v in enumerate(vals)}
  assert set(x)==set(names)
  xs.append([x[a] for a in names]);us.append([x[a] for a in names if a.startswith(('palm','rotation','pre','close'))]);cs.append((p[::4]-pose[:3])@R/.10)
 fullset=sorted((obj,j) for obj in OBJECTS for j in range(10))
 ix=np.arange(n,n+len(rs));train=np.flatnonzero(env['elig'])
 sx=StandardScaler().fit(env['X'][train]);mod=LogisticRegression(max_iter=2000,C=1,random_state=0).fit(sx.transform(env['X'][train]),env['Y'][train])
 lr=mod.predict_proba(sx.transform(xs))[:,1]
 for k,v in [('U',us),('C',cs),('Y',np.zeros(len(rs),dtype=int))]:
  env[k]=np.concatenate([env[k],np.asarray(v,dtype=env[k].dtype)],axis=0)
 pn=np.stack([env['scores'](train,ix,s) for s in (17,29,53)]).mean(0)
 scores=[];picks=[]
 for obj,j in fullset:
  g=groups[obj,j]
  if not g:
   for k in ('Geometry','LR','PointNet'):picks.append(dict(object_id=obj,scene=j,pool_n=0,method=k,candidate=''))
   continue
  p,mu=d[obj,j];angles=[float(rs[i]['angle']) for i in g]
  geom=env['geom'];geom.P['angles']=angles
  gg={r['angle']:r['score'] for r in geom.order(dict(x=mu[0],y=mu[1],center_z=mu[2],diameter=np.ptp(p[:,:2],axis=0).mean()),None)[1]}
  vals=dict(Geometry=np.array([gg[a] for a in angles]),LR=lr[g],PointNet=pn[g])
  for l,i in enumerate(g):
   scores.append(dict(object_id=obj,scene=j,candidate=rs[i]['candidate'],**{k:float(v[l]) for k,v in vals.items()}))
  for k,v in vals.items():picks.append(dict(object_id=obj,scene=j,pool_n=len(g),method=k,candidate=rs[g[int(np.argmax(v))]]['candidate']))
 write(OUT/'scores.csv',scores);write(OUT/'frozen_top1.csv',picks)
 (OUT/'frozen.json').write_text(json.dumps(dict(selection_sha256=sha(OUT/'frozen_top1.csv'),score_sha256=sha(OUT/'scores.csv'),train=len(train),positive=int(env['Y'][train].sum()),objects=OBJECTS,scenes=30,features=names,uses_existing_ideal_object_masks=True),indent=2))
 print('FROZEN',len(rs),len(picks),len({p['candidate'] for p in picks if p['candidate']}),flush=True)
def test():
 top=OUT/'frozen_top1.csv'
 assert sha(top)==json.loads((OUT/'frozen.json').read_text())['selection_sha256']
 picks=read(top);keys={(r['object_id'],r['scene'],r['candidate'],0,0) for r in picks if r['candidate']}
 rec={}
 for name in ('primary.jsonl','accept.jsonl','supplement.jsonl'):
  path=(OUT if name.startswith('supplement') else BASE)/name
  if not path.exists():continue
  with path.open() as f:
   for l in f:
    r=json.loads(l);k=tuple(r[:5])
    if k in keys:
     assert k not in rec or rec[k]==r
     rec[k]=r
 missing=sorted(keys-rec.keys())
 print('REUSE',len(rec),'MISSING',len(missing),flush=True)
 if missing:
  import runpy,multiprocessing
  code=(BASE/'run_primary.py').read_text().split("if __name__=='__main__':")[0]
  import types
  mod=types.ModuleType('task05_exec');sys.modules[mod.__name__]=mod
  exec(compile(code,str(BASE/'run_primary.py'),'exec'),mod.__dict__)
  for obj in OBJECTS:mod.ex.model(obj)
  with (OUT/'supplement.jsonl').open('a',buffering=1) as f,multiprocessing.Pool(5) as pool:
   for row in pool.imap_unordered(mod.execute,missing):
    rec[tuple(row[:5])]=row
    print(json.dumps(row,allow_nan=False),file=f)
  os.chdir(ROOT)
 assert rec.keys()==keys
 result=[]
 for p in picks:
  k=(p['object_id'],p['scene'],p['candidate'],0,0)
  if p['candidate']:
   r=rec[k];flags=r[10:15];invalid=int(any(flags));failure=r[9] or ('physics_flag' if invalid else '')
   result.append(dict(**p,execution=int(r[5]),raw_lift=r[6] or 0,lift=(r[6] or 0)*(1-invalid),carry=(r[7] or 0)*(1-invalid),place=(r[8] or 0)*(1-invalid),physics_flag=invalid,reason=failure))
  else:result.append(dict(**p,execution=0,raw_lift=0,lift=0,carry=0,place=0,physics_flag=0,reason='no_planning_candidate'))
 write(OUT/'outcomes.csv',result)
 for o in ('all',*OBJECTS):
  for m in ('Geometry','LR','PointNet'):
   rs=[r for r in result if r['method']==m and (o=='all' or o==r['object_id'])]
   print(o,m,len(rs),*[sum(r[k] for r in rs) for k in ('execution','raw_lift','lift','carry','place','physics_flag')],collections.Counter(r['reason'] for r in rs))
if __name__=='__main__':{'predict':predict,'test':test}[sys.argv[1]]()
