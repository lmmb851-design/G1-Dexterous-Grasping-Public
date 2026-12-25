from pathlib import Path
import os
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent
P=D.parent/'TASK_36_RANKING_LABEL_EXPANSION/run.py'
exec(compile(P.read_text().rsplit("if __name__==",1)[0],str(P),'exec'))
def get_source():
 src=inspect.getsource(b.world.model.__wrapped__)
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
  if k in ('013','017'):
   for node in tree.getroot().find('asset').findall('mesh'):
    if node.get('file','').startswith('assets/'+k):node.set('file',str(asset/Path(node.get('file')).name))
  return tree
 previous=b.build_xml; env=dict(previous.__globals__)
 text=get_source()
 exec(text,env);previous_build=env['build_xml']
 old_model=b.ex.model
 def base_model(k):
  if k not in ('013','017'):return old_model(k)
  return b.mj.MjModel.from_xml_string(b.ET.tostring(adapter(k).getroot(),encoding='unicode'))
 b.build_xml=adapter;original=adapter;b.ex.model=base_model;w.base=b.ex.model(k)
 def estimate(P):
  dim=np.array(b.ex.meta[k]['dims']);rad=np.mean(dim[:2])/2;zz=b.ex.table_z+dim[2]/2
  xy=P[:,:2]
  x=least_squares(lambda x:np.linalg.norm(P-np.r_[x,zz],axis=1)-rad,(xy.min(0)+xy.max(0))/2,bounds=([.20,-.40],[.47,-.17]),loss='soft_l1',f_scale=.003)
  return np.r_[x.x,zz,1,0,0,0]
 legacy=D.parent/'TASK_01_FEASIBILITY'
 r=next(r for r in csv.DictReader((legacy/'ORACLE.csv').open()) if r['trial_id']==f'{k}_0_0_0')
 ref={key:json.loads(r[key]) for key in ('palm_relative_pose','approach_direction','pregrasp_distance','hand_pregrasp_6d','hand_close_6d')}
 base=json.loads(r['ground_truth_object_pose']);members=diversify(ref)
 cases=json.loads((D/'FORMAL_FROZEN.json').read_text())['formal_cases'][k]
 old_clear=b.ex.clearance
 verts=[]
 for i in range(w.base.ngeom):
  geom=w.base.geom(i)
  if not geom.name.startswith('proxy'):continue
  j=int(w.base.geom_dataid[i]);a=w.base.mesh_vertadr[j];n=w.base.mesh_vertnum[j]
  verts.append(w.base.mesh_vert[a:a+n]@b.ex.mat(geom.quat).T+geom.pos)
 verts=np.vstack(verts)
 def clear(k,q):
  if k not in ("013","017"):return old_clear(k,q)
  z=b.ex.R.from_quat(q[:,[4,5,6,3]]).as_matrix()[:,2,:]
  below=np.concatenate([(-x@verts.T).max(1) for x in np.array_split(z,12)])
  return (q[:,2]-b.ex.table_z-below)*1000
 b.ex.clearance=clear
 jobs=[];tracking=[]
 for s in cases:
  truth=np.array(s['pose'])
  try:e=estimate(depth_points(truth,f'{k}_{s["id"]}')).tolist()
  except ValueError:e=None
  tracking.append(dict(scene=s['id'],error_mm=None if e is None else float(np.linalg.norm(np.array(e[:3])-truth[:3])*1000)))
  jobs.extend((s,e,m,'formal_fruit') for m in members)
 (D/f'{k}_LOCALIZATION.json').write_text(json.dumps(tracking,indent=2))
 with Pool(8) as pool:rows=pool.map(worker,jobs)
 assert len(rows)==84
 b.write(D/f'{k}_LABELS.csv',[dict({'pitch':'','distance_m':''},**r) if 'pitch' not in r else r for r in rows])
 print(k,len(rows),{x:sum(int(r[x] or 0) for r in rows) for x in ('plan','qualified_lift','place')},flush=True)
