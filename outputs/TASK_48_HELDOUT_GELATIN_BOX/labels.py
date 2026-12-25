from pathlib import Path
import os
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent
P=D.parent/'TASK_36_RANKING_LABEL_EXPANSION/run.py'
exec(compile(P.read_text().rsplit("if __name__==",1)[0],str(P),'exec'))
def get_source():
 src=inspect.getsource(b.world.model.__wrapped__)
 src=src.replace('("004","008")','("004","008","009")')
 return src[src.index("def model(k):"):src.index("    m = mj.MjModel")].replace("def model(k):","def build_xml(k):")+"    return x\n"

def precheck(job):
 s,e,member=job;cc=member['c'];reason='localization_failed'
 if e is not None:
  e=np.array(e)
  for pitch,length in ((0,None),(20,None),(20,.050),(20,.035)):
   m=w.model(0,pitch)
   for name,ang,axis in park:
    d=m.body(name);d.quat[:]=park_q(d.quat,axis,ang)
   b.mj.mj_setConst(m,b.mj.MjData(m))
   target,R,v0=b.pose_world(e,cc)
   c1=dict(cc,pregrasp_distance=length) if length is not None else cc
   _,_,v=b.pose_world(e,c1)
   alt['capture'].clear();cmd,why,_=alt['arm_plan'](m,e,c1,target,R,v,v0)
   gap=w.p.geomgap(m,e,alt['capture']['Q']) if cmd is not None else None
   reason=why or ('ok' if gap is not None and gap>=2 else 'clearance_lt_2mm')
   if reason=='ok':break
 return dict(object_id=k,scene=s['id'],input_mode=s['input_mode'],family=member['family'],plan=int(reason=='ok'),reason=reason)
if __name__=='__main__':
 cache=w.p.init();b=w.p.b;ns['b']=b;w.b=b;original=b.build_xml;ns['D']=D
 arm=inspect.getsource(b.arm_plan);alt=dict(cache,capture={})
 exec(arm.replace('dest,dest-v','dest,dest-v_retreat').replace('(m,est,c,target,R,v):','(m,est,c,target,R,v,v_retreat):').replace('    V=np.gradient(Q,DT,axis=0)','    capture["Q"]=Q.copy()\n    V=np.gradient(Q,DT,axis=0)'),alt)
 k=os.environ['FRUIT'];ns['k']=k
 asset=D.parent/'TASK_01_FEASIBILITY/assets'
 b.ex.meta[k]=json.loads((asset/'metadata.json').read_text())[k]
 def adapter(k):
  tree=previous_build(k)
  if k in ('009',):
   for node in tree.getroot().find('asset').findall('mesh'):
    if node.get('file','').startswith('assets/'+k):node.set('file',str(asset/Path(node.get('file')).name))
  return tree
 previous=b.build_xml; env=dict(previous.__globals__)
 text=get_source()
 exec(text,env);previous_build=env['build_xml']
 old_model=b.ex.model
 def base_model(k):
  if k not in ('009',):return old_model(k)
  return b.mj.MjModel.from_xml_string(b.ET.tostring(adapter(k).getroot(),encoding='unicode'))
 b.build_xml=adapter;original=adapter;b.ex.model=base_model;w.base=b.ex.model(k)
 mesh=trimesh.load_mesh(asset/f'{k}.obj',process=False)
 mesh_tree=cKDTree(trimesh.sample.sample_surface(mesh,24000,seed=3636)[0])
 def estimate(P):
  return register_box(P)
 legacy=D.parent/'TASK_01_FEASIBILITY'
 r=next(r for r in csv.DictReader((legacy/'ORACLE.csv').open()) if r['trial_id']==f'{k}_0_1_0')
 ref={key:json.loads(r[key]) for key in ('palm_relative_pose','approach_direction','pregrasp_distance','hand_pregrasp_6d','hand_close_6d')}
 base=json.loads(r['ground_truth_object_pose']);members=diversify(ref)
 rng=np.random.default_rng(4820261219)
 cases=[]
 for i in range(12):
  band=('near','mid','far')[i//4]
  bx=(.304,.324,.344)[i//4]
  x=bx+rng.uniform(-.007,.007);y=-.285+rng.uniform(-.018,.018)
  yaw=rng.uniform(-25,25)
  cases.append(dict(id=i,band=band,pose=[float(x),float(y),base[2],*b.ex.quat(b.ex.rot(yaw))],yaw_deg=float(yaw)))
 protocol=dict(seed=4820261219,formal_cases={k:cases},reference='009_0_1_0 historical scene-zero candidate that lifted but did not complete take-and-place; not selected on test',families=CAND,training_rows=74,box_physics='dimension-matched box proxy as original benchmark; actual scan for RGB-D',pose_source='single RGB-D simulated depth, known upright template; existing TASK36 multi-start registration',metrics='same TASK46 definitions; planning rejects included in scene denominator')
 import hashlib
 text=json.dumps(protocol,indent=2)
 (D/'FORMAL_FROZEN.json').write_text(text);print('FROZEN',hashlib.sha256(text.encode()).hexdigest(),flush=True)
 old_clear=b.ex.clearance
 # Same axis-aligned rigid box proxy protocol as original benchmark and 004/008.
 half=np.array(b.ex.meta[k]['dims'])/2
 assert all(w.base.geom(i).type == b.mj.mjtGeom.mjGEOM_BOX for i in range(w.base.ngeom) if w.base.geom(i).name.startswith('proxy'))
 def clear(k,q):
  if k!='009':return old_clear(k,q)
  z=b.ex.R.from_quat(q[:,[4,5,6,3]]).as_matrix()[:,2,:]
  return (q[:,2]-b.ex.table_z-np.abs(z)@half)*1000
 b.ex.clearance=clear
 jobs=[];tracking=[]
 for s in cases:
  truth=np.array(s['pose'])
  try:e=estimate(depth_points(truth,f'{k}_{s["id"]}')).tolist()
  except ValueError:e=None
  tracking.append(dict(scene=s['id'],error_mm=None if e is None else float(np.linalg.norm(np.array(e[:3])-truth[:3])*1000),yaw_error_deg=None if e is None else float(np.rad2deg(2*np.arccos(np.clip(abs(np.dot(e[3:],truth[3:])),0,1))))))
  jobs.extend((s,e,m,'heldout_gelatin') for m in members)
 (D/f'{k}_LOCALIZATION.json').write_text(json.dumps(tracking,indent=2))
 with Pool(8) as pool:rows=pool.map(worker,jobs)
 assert len(rows)==84
 b.write(D/f'{k}_LABELS.csv',[dict({'pitch':'','distance_m':''},**r) if 'pitch' not in r else r for r in rows])
 print(k,len(rows),{x:sum(int(r[x] or 0) for r in rows) for x in ('plan','qualified_lift','place')},flush=True)
