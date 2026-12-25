from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
D=HERE
P=D.parent/'TASK_36_RANKING_LABEL_EXPANSION/run.py'
exec(compile(P.read_text().rsplit("if __name__==",1)[0],str(P),'exec'))
TRAIN=('002','003','004','005','006','009','010','013','017','018','021','022')
LEGACY={'005':'005_0_0_0','006':'006_0_1_0','009':'009_0_1_0','013':'013_0_0_0','017':'017_0_0_0'}
NEW={'003':'004','018':'013','022':'021'}
KEYS=('palm_relative_pose','approach_direction','pregrasp_distance','hand_pregrasp_6d','hand_close_6d')
def loadj(p):return json.loads(p.read_text())
def ref_for(k, assets):
 if k in ('002','021'):
  task='TASK_30_WAIST_APPROACH_HELDOUT' if k=='002' else 'TASK_31_BOTTLE_TRANSFER'
  pp=loadj(HERE.parent/task/'PROTOCOL.json')
  return pp['grasp'],pp['cases'][0]['pose'][2],task
 if k in LEGACY:
  r=next(r for r in csv.DictReader((assets.parent/'ORACLE.csv').open()) if r['trial_id']==LEGACY[k])
  return {key:json.loads(r[key]) for key in KEYS},json.loads(r['ground_truth_object_pose'])[2],LEGACY[k]
 r=next(r for r in csv.DictReader((HERE.parent/'TASK_11A_REVO_BENCH/REPEAT.csv').open()) if r['object_id']==k and r['mode']=='G1' and r['scene']=='0')
 return json.loads(r['reference']),json.loads(r['nominal_pose'])[2],'TASK_11A:'+k
def take_rows(m,path):
 text=path.read_text()
 with path.open(newline='') as f: rr=list(csv.DictReader(f))
 assert 0<len(rr)<=80
 assert len({r['scene_id'] for r in rr})==len(rr)
 assert all(x['object_id']==m and x['role']=='train_base' and x['scene_id'].startswith('R01_'+m+'_') for x in rr)
 return rr
if __name__=='__main__':
 import copy
 k=sys.argv[1];assert k in TRAIN
 scenes=take_rows(k,Path(sys.argv[2]).resolve())
 D=Path(sys.argv[3]).resolve();D.mkdir(exist_ok=False)
 only_static='--static-only' in sys.argv[4:]
 cache=w.p.init();b=w.p.b;ns['b']=b;w.b=b;original=b.build_xml;ns['D']=D;ns['k']=k
 arm=inspect.getsource(b.arm_plan);alt=dict(cache,capture={})
 exec(arm.replace('dest,dest-v','dest,dest-v_retreat').replace('(m,est,c,target,R,v):','(m,est,c,target,R,v,v_retreat):').replace('    V=np.gradient(Q,DT,axis=0)','    capture["Q"]=Q.copy()\n    V=np.gradient(Q,DT,axis=0)'),alt)
 oldassets=HERE.parent/'TASK_01_FEASIBILITY/assets'; newassets=HERE/'assets'
 default_assets=HERE.parents[1]/'work/t5/assets'
 active=newassets if k in NEW else oldassets if k in LEGACY else default_assets
 ref,z,source=ref_for(NEW[k] if k in NEW else k,oldassets)
 if k in LEGACY or k in NEW:
  b.ex.meta[k]=loadj(active/'metadata.json')[k]
  previous=b.build_xml; env=dict(previous.__globals__)
  src=inspect.getsource(b.world.model.__wrapped__)
  src=src.replace('if k == "002":','if k in ("002","005"):').replace('("004","008")','("004","008","009","003")')
  txt=src[src.index('def model(k):'):src.index('    m = mj.MjModel')].replace('def model(k):','def build_xml(k):')+'    return x\n'
  exec(txt,env)
  def adapter(kk):
   tree=env['build_xml'](kk)
   for node in tree.getroot().find('asset').findall('mesh'):
    file=node.get('file','')
    if file.startswith('assets/'+kk):
     path=active/Path(file).name
     assert path.is_file(),path
     node.set('file',str(path))
   return tree
  def base_model(kk):
   return b.mj.MjModel.from_xml_string(b.ET.tostring(adapter(kk).getroot(),encoding='unicode'))
  b.build_xml=adapter;original=adapter;b.ex.model=base_model
 w.base=b.ex.model(k)
 if k in NEW:
  ref=copy.deepcopy(ref)
  dims=np.asarray(b.ex.meta[k]['dims'])
  old=np.asarray((loadj(oldassets/'metadata.json') if NEW[k] in LEGACY else loadj(default_assets/'metadata.json'))[NEW[k]]['dims'])
  # Retarget only the reference wrist placement by the radial change in object extent.
  # Orientation, open/close joint targets, approach, controller and planner are unchanged.
  v0=np.asarray(ref['palm_relative_pose'][:2])
  u=v0/np.linalg.norm(v0)
  diff=.5*float(np.abs(u)@(dims[:2]-old[:2]))
  ref['palm_relative_pose'][:2]=(v0+u*diff).tolist()
  ref['palm_relative_pose'][2]=float(ref['palm_relative_pose'][2]*dims[2]/old[2])
  z=.84+float(dims[2])/2+.0002
  # Use exactly the same arm, physics and table model to validate settling off-hand.
  m=w.base; dd=b.mj.MjData(m)
  dd.qpos[:]=m.qpos0
  arm=np.arange(7,dtype=int)
  dd.qpos[arm]=b.ex.HOME
  dd.ctrl[6:13]=b.ex.HOME
  tadr=int(m.joint('object_free').qposadr[0]); tv=int(m.joint('object_free').dofadr[0])
  dd.qpos[tadr:tadr+7]=[.315,-.27,z+.001,1,0,0,0]
  b.mj.mj_forward(m,dd)
  for _ in range(round(1.25/m.opt.timestep)):
   dd.ctrl[6:13]=b.ex.HOME+dd.qfrc_bias[:7]/m.actuator_gainprm[6:13,0]
   b.mj.mj_step(m,dd)
  obj=dd.qpos[tadr:tadr+7].copy()
  tilt=float(np.degrees(np.arccos(np.clip(b.ex.mat(obj[3:])[2,2],-1,1))))
  speed=float(np.linalg.norm(dd.qvel[tv:tv+3]))
  xy=float(np.linalg.norm(obj[:2]-[.315,-.27]))
  passed=not dd.warning.number.any() and speed<.003 and xy<.006 and tilt<6 and abs(float(obj[2])-z)<.006
  results_static=dict(settled_z_m=float(obj[2]),speed_m_s=speed,xy_m=xy,tilt_deg=tilt,passed=bool(passed))
  (D/'DROP_GATE.json').write_text(json.dumps(results_static,indent=2))
  print(k,'STATIC',results_static,flush=True)
  if not passed:raise SystemExit(51)
  z=float(obj[2])
 if only_static:raise SystemExit(0)
 if k in ('003','004','006','009','010','021','022'):
  mesh=trimesh.load_mesh(active/f'{k}.obj',process=False)
  mesh_tree=cKDTree(trimesh.sample.sample_surface(mesh,24000,seed=321219 if k in ('021','022') else 3636)[0])
 default_estimate=estimate
 def estimate(P):
  if k in ('002','021','022'):return default_estimate(P)
  if k in ('003','004','006','009','010'):return register_box(P)
  dim=np.array(b.ex.meta[k]['dims']);base_z=b.ex.table_z+dim[2]/2;xy=P[:,:2];rad=np.mean(dim[:2])/2
  if k=='005':
   xy=P[(P[:,2]>b.ex.table_z+.025)&(P[:,2]<b.ex.table_z+dim[2]-.018),:2]
   if len(xy)<30:raise ValueError('too_few_side_points')
   residual=lambda q:np.linalg.norm(xy-q,axis=1)-rad
  else:residual=lambda q:np.linalg.norm(P-np.r_[q,base_z],axis=1)-rad
  f=least_squares(residual,(xy.min(0)+xy.max(0))/2,bounds=([.20,-.40],[.47,-.17]),loss='soft_l1',f_scale=.003)
  return np.r_[f.x,base_z,1,0,0,0]
 if k in LEGACY or k in NEW:
  default_clear=b.ex.clearance
  dims=np.asarray(b.ex.meta[k]['dims'])/2
  verts=[]
  for i in range(w.base.ngeom):
   g=w.base.geom(i)
   if not g.name.startswith('proxy') or k in ('003','005','009'):continue
   j=int(w.base.geom_dataid[i]);a=w.base.mesh_vertadr[j];n=w.base.mesh_vertnum[j]
   verts.append(w.base.mesh_vert[a:a+n]@b.ex.mat(g.quat).T+g.pos)
  if verts:verts=np.vstack(verts)
  def clear(kk,q):
   zdir=b.ex.R.from_quat(q[:,[4,5,6,3]]).as_matrix()[:,2,:]
   if kk in ('003','009'):below=np.abs(zdir)@dims
   elif kk=='005':below=dims[2]*abs(zdir[:,2])+dims[0]*np.linalg.norm(zdir[:,:2],axis=1)
   else:below=np.concatenate([(-x@verts.T).max(1) for x in np.array_split(zdir,12)])
   return (q[:,2]-b.ex.table_z-below)*1000
  b.ex.clearance=clear
 cases=[dict(id=s['scene_id'],band=s['band'],pose=[float(s['x_m']),float(s['y_m']),z,*b.ex.quat(b.ex.rot(float(s['yaw_deg'])))]) for s in scenes]
 (D/'CASES.json').write_text(json.dumps(dict(object_id=k,role='train_base',reference_source=source,reference_pose=ref,pose_cases=cases,families=list(CAND)),indent=2))
 jobs=[];loc=[]
 for s in cases:
  truth=np.asarray(s['pose'])
  try:ep=estimate(depth_points(truth,f'{k}_{s["id"]}')).tolist();err=float(np.linalg.norm(np.asarray(ep[:3])-truth[:3])*1e3)
  except (ValueError,RuntimeError) as exc:
   if not isinstance(exc,ValueError):raise
   ep=None;err=None
  loc.append(dict(scene=s['id'],estimate=ep,error_mm=err))
  print(k,s['id'],'depth_mm',err,flush=True)
  jobs.extend((s,ep,m,'train_base') for m in diversify(ref))
 (D/'LOCALIZATION.json').write_text(json.dumps(loc,indent=2))
 rows=[]
 with Pool(4) as pool:
  for r in pool.imap(worker,jobs):
   r.update(scene_id=r['scene'],role='train_base')
   rows.append(r)
 assert len(rows)==len(cases)*7 and len({(r['scene_id'],r['family']) for r in rows})==len(rows)
 b.write(D/'LABELS.csv',[dict({'pitch':'','distance_m':''},**r) if 'pitch' not in r else r for r in rows])
 print(k,'rows',len(rows),'planned',sum(int(r['plan']) for r in rows),'stable',sum(int(r['qualified_lift'] or 0) for r in rows),'placed',sum(int(r['place']) for r in rows),flush=True)

