from experiment import *
from poses import start_pose,nominal
from scipy.stats import qmc
D=Path('CANDIDATE_DATASET')
@lru_cache(None)
def scene(k,j):
 with np.load(D/f'obs_{k}_{j}.npz') as z: center=z['center']
 return start_pose(k,j),np.r_[center,1.,0,0,0]
def generate(k,i,x):
 j=i%5
 p,obs=scene(k,j)
 kw=nominal(k)
 for axis,val in zip(['a','z','x','y','roll','pitch'],x[:6]*[13,9,8,10,6,5]):
  kw[axis]=kw.get(axis,0)+val
 kw['aux']=x[6]*.15;kw['dist']=75+8*x[7]
 c=candidate(k,obs,**kw)
 c['hand_pregrasp_6d']=((x[8:14]+1)*np.array([.055,.13,.08,.08,.08,.08])).tolist()
 limits=np.array([1.03,1.57,1.41,1.41,1.41,1.41])
 close=np.array(c['hand_close_6d'])
 c['hand_close_6d']=(close + np.where(x[14:]>0,np.minimum(limits-close,.12),.25)*x[14:]).tolist()
 return c
def manifest():
 jobs=[];refs=[];audit=[];ids=[]
 for k in sorted(meta):
  samples=qmc.LatinHypercube(20,seed=3000+int(k)).random(100)*2-1
  for i,x in enumerate(samples):
   j=i%5;name=f'{k}_{i:03}'
   p,obs=scene(k,j)
   c=generate(k,i,x);ids.append(name)
   refs.append(dict(candidate=name,object_id=k,scene=j,observation=f'obs_{k}_{j}.npz',**c))
   seed=30080+j
   angles=np.random.default_rng(seed).uniform(0,2*np.pi,4)
   for mm,theta in zip([0,3,5,8,10],[0,*angles]):
    e=obs.copy()
    e[:2]+=.001*mm*np.array([np.cos(theta),np.sin(theta)])
    uid=f'{name}_{mm}'
    jobs.append((uid,'F1','P0',k,p,e,c))
    audit.append(dict(trial_id=uid,candidate=name,scene=j,mm=mm,seed=seed,truth=p.tolist(),estimate=e.tolist(),injection_mm=((e-obs)[:2]*1000).tolist(),total_xy_mm=((e-p)[:2]*1000).tolist()))
 assert len(set(json.dumps(r['palm_relative_pose']) for r in refs))==500
 return jobs,refs,audit
if __name__=='__main__':
 assert json.load(open('TABLES/gate.json'))['passed']
 part=sys.argv[1]
 jobs,refs,audit=manifest()
 if part=='first':
  pd.DataFrame(refs).to_csv(D/'candidates.csv',index=False)
  pd.DataFrame(audit).to_csv(D/'audit_only.csv',index=False)
  jobs=[j for j in jobs if int(j[0][4:7])<20 and j[0].endswith('_0')]
 elif part=='rest':
  assert json.load(open('TABLES/pilot.json'))['passed']
 else:raise ValueError
 batch('sample',jobs)
