from pathlib import Path
import inspect
D=Path(__file__).resolve().parent
S=D.parent/'TASK_42_PRECONTACT_FEATURES/run.py'
src=S.read_text().rsplit("if __name__==",1)[0]
src=src.replace('exec(compile(code,str(score),\'exec\'))','code=code.replace("(D.parent/\'TASK_38_SHAPE_TRANSFER\' if k==\'010\' else L if k==\'004\' else V)","(D if k==\'005\' else L if k==\'004\' else V)")\nexec(compile(code,str(score),\'exec\'))')
exec(compile(src,str(S),'exec'))
def get_source():
 src=inspect.getsource(b.world.model.__wrapped__)
 return src[src.index("def model(k):"):src.index("    m = mj.MjModel")].replace("def model(k):","def build_xml(k):")+"    return x\n"

old=list(csv.DictReader((L/'NEW_LABELS.csv').open()))
test=list(csv.DictReader((D/'SOUP_CAN.csv').open()))
rows=[r for r in old+test if r['plan']=='1']
# No executed force values or labels are used in features.
orig_sensor=w.sensor
def sensor(k,i):
 if k!='005':return orig_sensor(k,i)
 with np.load(D/f'{k}_{i}_rgbd.npz') as z:
  return z['depth_m'].copy(),z['R'].copy(),z['t'].copy(),float(z['focal']),None
w.sensor=sensor
asset=D.parent/'TASK_01_FEASIBILITY/assets'
b.ex.meta['005']=json.loads((asset/'metadata.json').read_text())['005']
base_bld=b.build_xml;env=dict(base_bld.__globals__)
exec(get_source().replace('if k == "002":','if k in ("002","005"):'),env)
def wrapped(k):
 tree=env['build_xml'](k)
 if k=='005':tree.getroot().find('.//mesh[@name="scan"]').set('file',str(asset/'005.obj'))
 return tree
b.build_xml=wrapped
old_model=b.ex.model
b.ex.model=lambda k:b.mj.MjModel.from_xml_string(b.ET.tostring(wrapped(k).getroot(),encoding='unicode')) if k=='005' else old_model(k)
x,p,g=map(np.array,zip(*map(feat,rows)));u=np.array([local(r) for r in rows])
y=np.array([int(r['qualified_lift']) for r in rows]);yyplace=np.array([int(r['place']) for r in rows])
mask=np.array([r['split'] in ('training_pool','heldout_object') for r in rows])
assert mask.sum()==74 and all(r['object_id']!='005' for i,r in enumerate(rows) if mask[i])
groups={i:np.array([j for j,r in enumerate(rows) if r['object_id']=='005' and int(r['scene'])==i],dtype=int) for i in range(4)}
results=[]
for variant,X in [('global',x),('global_local',np.c_[x,u])]:
 X=StandardScaler().fit(X[mask]).transform(X)
 f,pp,yy=[torch.as_tensor(z,dtype=torch.float32) for z in (X,p,y)]
 v={'geometry':g,'LR':LogisticRegression(C=1.,max_iter=250,random_state=371219).fit(X[mask],y[mask]).decision_function(X)}
 for mode,zero in (('PointNet',False),('no_raw_cloud',True)):
  v[mode]=np.mean([fit(f,pp,yy,mask,seed,zero)[1] for seed in (37,137,237)],axis=0)
 for mode,sc in v.items():
  for i,ix in groups.items():
   j=ix[sc[ix].argmax()] if len(ix) else None
   results.append(dict(variant=variant,method=mode,scene=i,eligible=len(ix),lift=int(y[j]) if j is not None else 0,place=int(yyplace[j]) if j is not None else 0,oracle_lift=int(y[ix].max(initial=0)),oracle_place=int(yyplace[ix].max(initial=0)),choice=rows[j]['family'] if j is not None else '',pairs=pair(y[ix],sc[ix])))
  rr=[r for r in results if (r['variant'],r['method'])==(variant,mode)]
  print(variant,mode,[(r['choice'],r['lift'],r['place']) for r in rr],flush=True)
print('UPPER_BOUND',[(j,len(ix),int(y[ix].max(initial=0)),int(yyplace[ix].max(initial=0))) for j,ix in groups.items()],flush=True)
with (D/'PAIRED.csv').open('w',newline='') as o:
 writer=csv.DictWriter(o,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
