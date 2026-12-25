from pathlib import Path
import sys,os,csv,json,inspect,copy
HERE=Path(__file__).resolve().parent
REPRO=HERE.parent.parent/'G1_repro_20261219'
base=HERE.parent
UP=REPRO/'outputs/TASK_36_RANKING_LABEL_EXPANSION/run.py'
# Run the frozen task in isolated memory, with the original import resolution.
__file__=str(UP)
exec(compile(UP.read_text().rsplit('if __name__==',1)[0],str(UP),'exec'))
__file__=str(HERE/'simulate.py')
def init_final(k,Dout):
 global b,D,alt,original,mesh_tree,estimate
 cache=w.p.init();b=w.p.b;ns['b']=b;w.b=b;D=Dout;ns['D']=D;ns['k']=k
 arm=inspect.getsource(b.arm_plan);alt=dict(cache,capture={})
 assert arm.count('dest,dest-v')==1
 exec(arm.replace('dest,dest-v','dest,dest-v_retreat').replace('(m,est,c,target,R,v):','(m,est,c,target,R,v,v_retreat):').replace('    V=np.gradient(Q,DT,axis=0)','    capture["Q"]=Q.copy()\n    V=np.gradient(Q,DT,axis=0)'),alt)
 asset=HERE/'assets'
 meta=json.loads((asset/'metadata.json').read_text())[k]
 b.ex.meta[k]=meta
 previous=b.build_xml; env=dict(previous.__globals__)
 src=inspect.getsource(b.world.model.__wrapped__)
 src=src.replace('if k == "002":','if k in ("002","001"):').replace('("004","008")','("004","008","036")')
 txt=src[src.index('def model(k):'):src.index('    m = mj.MjModel')].replace('def model(k):','def build_xml(k):')+'    return x\n'
 exec(txt,env)
 def adapter(kk):
  tree=env['build_xml'](kk)
  if kk==k:
   for node in tree.getroot().find('asset').findall('mesh'):
    if node.get('file','').startswith('assets/'+kk):
     p=asset/Path(node.get('file')).name
     assert p.is_file();node.set('file',str(p))
  return tree
 def base_model(kk):return b.mj.MjModel.from_xml_string(b.ET.tostring(adapter(kk).getroot(),encoding='unicode'))
 b.build_xml=adapter;original=adapter;b.ex.model=base_model;w.base=b.ex.model(k)
 dims=np.asarray(meta['dims'])/2
 verts=[]
 for i in range(w.base.ngeom):
  g=w.base.geom(i)
  if not g.name.startswith('proxy') or k in ('001','036'):continue
  j=int(w.base.geom_dataid[i]);a=int(w.base.mesh_vertadr[j]);n=int(w.base.mesh_vertnum[j])
  verts.append(w.base.mesh_vert[a:a+n]@b.ex.mat(g.quat).T+g.pos)
 if verts:verts=np.vstack(verts)
 def clear(kk,q):
  zdir=b.ex.R.from_quat(q[:,[4,5,6,3]]).as_matrix()[:,2,:]
  if kk=='001':below=dims[2]*abs(zdir[:,2])+dims[0]*np.linalg.norm(zdir[:,:2],axis=1)
  elif kk=='036':below=np.abs(zdir)@dims
  else:below=np.concatenate([(-x@verts.T).max(1) for x in np.array_split(zdir,12)])
  return (q[:,2]-b.ex.table_z-below)*1000
 b.ex.clearance=clear
 if k!='001':
  mesh=trimesh.load_mesh(asset/f'{k}.obj',process=False)
  mesh_tree=cKDTree(trimesh.sample.sample_surface(mesh,24000,seed=3636)[0])
 def estimate(P):
  if k!='001':return register_box(P)
  dim=b.ex.meta[k]['dims']
  xy=P[(P[:,2]>b.ex.table_z+.025)&(P[:,2]<b.ex.table_z+dim[2]-.018),:2]
  if len(xy)<30:raise ValueError('too_few_side_points')
  est=least_squares(lambda v:np.linalg.norm(xy-v,axis=1)-np.mean(dim[:2])/2,(xy.min(0)+xy.max(0))/2,bounds=([.20,-.40],[.47,-.17]),loss='soft_l1',f_scale=.003)
  return np.r_[est.x,b.ex.table_z+dim[2]/2,1,0,0,0]
 return meta
def upright(k):
 m=w.base;dd=b.mj.MjData(m)
 dd.qpos[:]=m.qpos0
 arm=np.arange(7,dtype=int)
 dd.qpos[arm]=b.ex.HOME;dd.ctrl[6:13]=b.ex.HOME
 adr=int(m.joint('object_free').qposadr[0]); vel=int(m.joint('object_free').dofadr[0])
 z=b.ex.table_z+b.ex.meta[k]['dims'][2]/2+.0002
 dd.qpos[adr:adr+7]=[.315,-.27,z,1,0,0,0]
 b.mj.mj_forward(m,dd)
 for i in range(round(2.0/m.opt.timestep)):
  dd.ctrl[6:13]=b.ex.HOME+dd.qfrc_bias[arm]/m.actuator_gainprm[6:13,0]
  b.mj.mj_step(m,dd)
 obj=dd.qpos[adr:adr+7].copy()
 tilt=float(np.degrees(np.arccos(np.clip(b.ex.mat(obj[3:])[2,2],-1,1))))
 speed=float(np.linalg.norm(dd.qvel[vel:vel+3]));xy=float(np.linalg.norm(obj[:2]-[.315,-.27]))
 passed=not dd.warning.number.any() and speed<.003 and xy<.006 and tilt<6 and abs(float(obj[2])-z)<.006
 return dict(object_id=k,settled_z_m=float(obj[2]),speed_m_s=speed,xy_m=xy,tilt_deg=tilt,passed=bool(passed))
def reference(k,meta):
 q=meta['reference']
 if q=='002':
  pp=json.loads((REPRO/'outputs/TASK_30_WAIST_APPROACH_HELDOUT/PROTOCOL.json').read_text())
  ref=copy.deepcopy(pp['grasp'])
  old=json.loads((REPRO/'work/t5/assets/metadata.json').read_text())[q]['dims']
 elif q=='004':
  r=next(r for r in csv.DictReader(open(REPRO/'outputs/TASK_11A_REVO_BENCH/REPEAT.csv')) if (r['object_id'],r['mode'],r['scene'])==(q,'G1','0'))
  ref=json.loads(r['reference'])
  old=json.loads((REPRO/'work/t5/assets/metadata.json').read_text())[q]['dims']
 elif q=='013':
  a=REPRO/'outputs/TASK_01_FEASIBILITY'
  r=next(r for r in csv.DictReader(open(a/'ORACLE.csv')) if r['trial_id']=='013_0_0_0')
  ref={key:json.loads(r[key]) for key in ('palm_relative_pose','approach_direction','pregrasp_distance','hand_pregrasp_6d','hand_close_6d')}
  old=json.loads((a/'assets/metadata.json').read_text())[q]['dims']
 else:raise RuntimeError(q)
 # Exactly the R01 bulk blind size retarget rule: translation only, no change of wrist orientation, joint targets, or approach.
 new=np.asarray(meta['dims']);old=np.asarray(old)
 v0=np.asarray(ref['palm_relative_pose'][:2]);u=v0/np.linalg.norm(v0)
 diff=.5*float(np.abs(u)@(new[:2]-old[:2]))
 ref['palm_relative_pose'][:2]=(v0+u*diff).tolist()
 ref['palm_relative_pose'][2]=float(ref['palm_relative_pose'][2]*new[2]/old[2])
 return ref
if __name__=='__main__':
 mode,k=sys.argv[1:3];assert k in ('001','012','016','025','036')
 Dout=HERE/('static' if mode=='static' else 'runs')/k
 Dout.mkdir(exist_ok=False,parents=True)
 meta=init_final(k,Dout)
 if mode=='static':
  audit=upright(k);audit['reference']=reference(k,meta)
  (Dout/'ASSET_PREFLIGHT.json').write_text(json.dumps(audit,indent=2))
  print(audit,flush=True);raise SystemExit
 assert mode=='run'
 audit=json.loads((HERE/'static'/k/'ASSET_PREFLIGHT.json').read_text())
 assert audit['passed']
 ref=audit['reference']; assert ref==reference(k,meta)
 members=diversify(ref)
 with (base/'R01_FROZEN_BATCH/locked_test_SCENES.csv').open() as p:ss=[r for r in csv.DictReader(p) if r['object_id']==k]
 assert len(ss)==30 and len({s['scene_id'] for s in ss})==30 and all(s['role']=='locked_test' and s['candidate_budget']=='7' for s in ss)
 cases=[dict(id=s['scene_id'],band=s['band'],pose=[float(s['x_m']),float(s['y_m']),audit['settled_z_m'],*b.ex.quat(b.ex.rot(float(s['yaw_deg'])))]) for s in ss]
 (D/'CASES.json').write_text(json.dumps(dict(object_id=k,reference_pose=ref,pose_cases=cases,families=list(CAND)),indent=2))
 jobs=[];loc=[]
 for s in cases:
  truth=np.asarray(s['pose'])
  try:ep=estimate(depth_points(truth,f'{k}_{s["id"]}')).tolist();err=float(np.linalg.norm(np.asarray(ep[:3])-truth[:3])*1e3)
  except ValueError:ep=None;err=None
  loc.append(dict(scene=s['id'],estimate=ep,error_mm=err))
  for member in members:jobs.append((s,ep,member,'locked_test'))
 (D/'LOCALIZATION.json').write_text(json.dumps(loc,indent=2))
 with (D/'LABELS.csv').open('w',newline='') as f, Pool(4) as pool:
  out=None
  for j,r in enumerate(pool.imap(worker,jobs),1):
   r=dict({'pitch':'','distance_m':''},**r)
   if out is None:out=csv.DictWriter(f,fieldnames=list(r));out.writeheader()
   out.writerow(r);f.flush()
   if j%7==0:print(k,j,len(jobs),flush=True)
 assert j==210

