from pathlib import Path
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent
P=D.parent/'TASK_36_RANKING_LABEL_EXPANSION/run.py'
exec(compile(P.read_text().rsplit("if __name__==",1)[0],str(P),'exec'))
def get_source():
 src=inspect.getsource(b.world.model.__wrapped__)
 return src[src.index("def model(k):"):src.index("    m = mj.MjModel")].replace("def model(k):","def build_xml(k):")+"    return x\n"

if __name__=='__main__':
 cache=w.p.init();b=w.p.b;ns['b']=b;w.b=b;original=b.build_xml;ns['D']=D
 arm=inspect.getsource(b.arm_plan);alt=dict(cache,capture={})
 exec(arm.replace('dest,dest-v','dest,dest-v_retreat').replace('(m,est,c,target,R,v):','(m,est,c,target,R,v,v_retreat):').replace('    V=np.gradient(Q,DT,axis=0)','    capture["Q"]=Q.copy()\n    V=np.gradient(Q,DT,axis=0)'),alt)
 k='005';ns['k']=k
 asset=D.parent/'TASK_01_FEASIBILITY/assets'
 b.ex.meta[k]=json.loads((asset/'metadata.json').read_text())[k]
 def adapter(k):
  tree=previous_build(k)
  if k=='005':tree.getroot().find('.//mesh[@name="scan"]').set('file',str(asset/'005.obj'))
  return tree
 previous=b.build_xml; env=dict(previous.__globals__)
 text=get_source().replace('if k == "002":','if k in ("002","005"):')
 exec(text,env);previous_build=env['build_xml']
 old_model=b.ex.model
 def base_model(k):
  if k!='005':return old_model(k)
  return b.mj.MjModel.from_xml_string(b.ET.tostring(adapter(k).getroot(),encoding='unicode'))
 b.build_xml=adapter;original=adapter;b.ex.model=base_model;w.base=b.ex.model(k)
 old_clear=b.ex.clearance;
 def cylinder_clear(k,q):
  if k!='005':return old_clear(k,q)
  R=Rotation.from_quat(q[:,[4,5,6,3]]).as_matrix()[:,2,:];dim=np.asarray(b.ex.meta[k]['dims'])/2
  return (q[:,2]-b.ex.table_z-dim[2]*abs(R[:,2])-dim[0]*np.linalg.norm(R[:,:2],axis=1))*1000
 b.ex.clearance=cylinder_clear
 exec(inspect.getsource(estimate).replace("k=='002'","k in ('002','005')"),globals())
 legacy=D.parent/'TASK_01_FEASIBILITY'
 r=next(r for r in csv.DictReader((legacy/'ORACLE.csv').open()) if r['trial_id']=='005_0_0_0')
 ref={key:json.loads(r[key]) for key in ('palm_relative_pose','approach_direction','pregrasp_distance','hand_pregrasp_6d','hand_close_6d')}
 base=json.loads(r['ground_truth_object_pose']);members=diversify(ref)
 rng=np.random.default_rng(381219)
 cases=[]
 for i,(x,y,yaw) in enumerate(((.305,-.278,-8),(.321,-.269,8),(.339,-.288,16),(.348,-.299,26))):
  dx,dy=rng.uniform(-.003,.003,2)
  cases.append(dict(id=i,band='normal' if i<2 else 'hard',pose=[x+dx,y+dy,base[2],*b.ex.quat(b.ex.rot(yaw)@b.ex.mat(base[3:]))]))
 (D/'PROTOCOL.json').write_text(json.dumps(dict(cases=cases,object_id=k,training='original 8 scenes vs same plus all 4 box scenes; frozen network',test='tomato soup can entirely out of training, new pose list frozen before rendering',families=CAND),indent=2))
 jobs=[]
 for s in cases:
  truth=np.array(s['pose'])
  try:p=estimate(depth_points(truth,f'{k}_{s["id"]}')).tolist()
  except ValueError:p=None
  print('depth',s['id'],None if p is None else float(np.linalg.norm(np.array(p[:3])-truth[:3])*1000),flush=True)
  jobs.extend((s,p,m,'new_heldout_object') for m in members)
 with Pool(6) as pool: rows=pool.map(worker,jobs)
 b.write(D/'SOUP_CAN.csv',[dict({'pitch':'','distance_m':''},**r) if 'pitch' not in r else r for r in rows])
 print('short_can',len(rows),{x:sum(int(r[x] or 0) for r in rows) for x in ('plan','qualified_lift','place')},flush=True)
