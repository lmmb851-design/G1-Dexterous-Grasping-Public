from pathlib import Path
import inspect
D=Path(__file__).resolve().parent
S=D.parent/'TASK_42_PRECONTACT_FEATURES/run.py'
src=S.read_text().rsplit("if __name__==",1)[0]
src=src.replace('exec(compile(code,str(score),\'exec\'))','code=code.replace("(D.parent/\'TASK_38_SHAPE_TRANSFER\' if k==\'010\' else L if k==\'004\' else V)","(D if k==\'005\' else L if k==\'004\' else V)")\nexec(compile(code,str(score),\'exec\'))')
exec(compile(src,str(S),'exec'))
def get_source():
 src=inspect.getsource(b.world.model.__wrapped__)
 src=src.replace('("004","008")','("004","008","009")')
 return src[src.index("def model(k):"):src.index("    m = mj.MjModel")].replace("def model(k):","def build_xml(k):")+"    return x\n"

old=list(csv.DictReader((L/'NEW_LABELS.csv').open()))
ids=('009',)
test=[r for k in ids for r in csv.DictReader((D/f'{k}_LABELS.csv').open())]
rows=[r for r in old+test if r['plan']=='1']
asset=D.parent/'TASK_01_FEASIBILITY/assets'
meta=json.loads((asset/'metadata.json').read_text())
for k in ids:b.ex.meta[k]=meta[k]
env=dict(b.build_xml.__globals__)
exec(get_source(),env)
orig=env["build_xml"]
def wrapped(k):
 tree=orig(k)
 if k in ids:
  for node in tree.getroot().find('asset').findall('mesh'):
   if node.get('file','').startswith('assets/'+k):node.set('file',str(asset/Path(node.get('file')).name))
 return tree
b.build_xml=wrapped;old_model=b.ex.model
b.ex.model=lambda k:b.mj.MjModel.from_xml_string(b.ET.tostring(wrapped(k).getroot(),encoding='unicode')) if k in ids else old_model(k)
orig_pts=points
def points(k,i):
 if k not in ids:return orig_pts(k,i)
 with np.load(D/f'{k}_{i}_rgbd.npz') as z:
  dep=z['depth_m'];h,w=dep.shape;v,u=np.where(z['foreground']);dd=dep[v,u];f=float(z['focal'])
  return np.c_[(u-(w-1)/2)*dd/f,((h-1)/2-v)*dd/f,-dd]@z['R'].T+z['t']
orig_sensor=w.sensor
def sensor(k,i):
 if k not in ids:return orig_sensor(k,i)
 with np.load(D/f'{k}_{i}_rgbd.npz') as z:return z['depth_m'],z['R'],z['t'],float(z['focal']),None
w.sensor=sensor
x,p,g=map(np.array,zip(*map(feat,rows)));u=np.array([local(r) for r in rows])
y=np.array([int(r['qualified_lift']) for r in rows]);yp=np.array([int(r['place']) for r in rows])
mask=np.array([r['split'] in ('training_pool','heldout_object') for r in rows])
assert mask.sum()==74 and not any(mask[i] and r['object_id'] in ids for i,r in enumerate(rows))
scores={'B':g}
for variant,X in [('base',x),('local',np.c_[x,u])]:
 X=StandardScaler().fit(X[mask]).transform(X)
 f,pp,yy=[torch.as_tensor(z,dtype=torch.float32) for z in (X,p,y)]
 scores['C' if variant=='base' else 'E']=LogisticRegression(C=1,max_iter=250,random_state=371219).fit(X[mask],y[mask]).decision_function(X)
 scores['D' if variant=='base' else 'F']=np.mean([fit(f,pp,yy,mask,seed,False)[1] for seed in (37,137,237)],axis=0)
out=[]
for k in ids:
 for i in range(12):
  ix=np.array([j for j,r in enumerate(rows) if r['object_id']==k and int(r['scene'])==i],int)
  for a in ('A','B','C','D','E','F','oracle'):
   yl=zz=0;chosen='';ppair=None
   if len(ix):
    if a=='A':yl=float(y[ix].mean());zz=float(yp[ix].mean());ppair=pair(y[ix],np.zeros(len(ix)))
    elif a=='oracle':yl=int(y[ix].max());zz=int(yp[ix].max())
    else:
     s=scores[a][ix];j=ix[s.argmax()];yl=int(y[j]);zz=int(yp[j]);chosen=rows[j]['family'];ppair=pair(y[ix],s)
   out.append(dict(object_id=k,scene=i,method=a,eligible=len(ix),lift=yl,place=zz,chosen=chosen,pair=ppair))
with (D/'PAIRED.csv').open('w',newline='') as o:
 writer=csv.DictWriter(o,fieldnames=list(out[0]));writer.writeheader();writer.writerows(out)
for k in (*ids,'all'):
 for a in ('A','B','C','D','E','F','oracle'):
  rr=[r for r in out if (k=='all' or k==r['object_id']) and r['method']==a]
  p0=[x['pair'] for x in rr if x['pair'] is not None]
  print(k,a,len(rr),sum(r['lift'] for r in rr),sum(r['place'] for r in rr),np.mean(p0) if p0 else None,flush=True)
