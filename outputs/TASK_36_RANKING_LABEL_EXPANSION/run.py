from pathlib import Path
import csv,inspect
D=Path(__file__).resolve().parent
S35=D.parent/'TASK_35_CANDIDATE_DIVERSITY/run.py'
exec(compile(S35.read_text().rsplit("if __name__==",1)[0],str(S35),'exec'))
import trimesh
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
CAND=('original','low','high','side_left','side_right','lighter_close','tripod')
def worker(j):
 s,pose,member,split=j
 global c
 c=member['c']
 key=f'{s["id"]}_{member["angle"]}'
 if pose is None:r=dict(plan=0,lift=0,place=0,reason='localization_failed')
 else:r=policy(np.array(s['pose']),np.array(pose),key,'expand')
 good=None
 if r['plan']:
  with np.load(D/f'{k}_{key}_expand_from_upright.npz') as z:
   sig=z['contacts'][:b.win(7.3,9.3).stop]
   good=int(r['lift'] and not (b.span(sig[:,8]>5)>=.1 or b.span(sig[:,8]>3)>=.5 or (sig[:,11]>.01).any()))
 return dict(object_id=k,scene=s['id'],band=s['band'],split=split,family=member['family'],pose=json.dumps(member['c']),estimate=json.dumps(pose),qualified_lift=good,**r)
def register_box(P):
 zz=b.ex.table_z+b.ex.meta[k]['dims'][2]/2
 P=P[::max(1,len(P)//900)]
 mid=(P[:,:2].min(0)+P[:,:2].max(0))/2
 def residual(v):return mesh_tree.query((P-np.r_[v[:2],zz])@b.ex.rot(np.rad2deg(v[2])))[0]
 # Known upright box and a fixed ±70° presentation envelope, no truth used.
 ss=[least_squares(residual,np.r_[mid,np.deg2rad(a)],bounds=([.2,-.40,np.deg2rad(-70)],[.47,-.17,np.deg2rad(70)]),diff_step=1e-3,loss='soft_l1',f_scale=.003,max_nfev=60) for a in (-60,-30,0,30,60)]
 f=min(ss,key=lambda a:a.cost)
 return np.r_[f.x[:2],zz,*b.ex.quat(b.ex.rot(np.rad2deg(f.x[2])))]
if __name__=='__main__':
 cache=w.p.init();b=w.p.b;ns['b']=b;w.b=b;original=b.build_xml;ns['D']=D
 arm=inspect.getsource(b.arm_plan);alt=dict(cache,capture={})
 exec(arm.replace('dest,dest-v','dest,dest-v_retreat').replace('(m,est,c,target,R,v):','(m,est,c,target,R,v,v_retreat):').replace('    V=np.gradient(Q,DT,axis=0)','    capture["Q"]=Q.copy()\n    V=np.gradient(Q,DT,axis=0)'),alt)
 obs=list(csv.DictReader(open(D.parent/'TASK_32_RGBD_POSE_PAIR/PAIRED.csv')))
 meta={'002':'TASK_30_WAIST_APPROACH_HELDOUT','021':'TASK_31_BOTTLE_TRANSFER'}
 pilot={0,4,12,20};test_ids={2,22}
 new_ids={2,6,14,16,18,22};outline={}
 for k,name in meta.items():
  z=json.loads((D.parent/name/'PROTOCOL.json').read_text())
  outline[k]=(z['grasp'],[s for s in z['cases'] if s['id'] in new_ids])
 k='004'
 r=next(r for r in csv.DictReader(open(D.parent/'TASK_11A_REVO_BENCH/REPEAT.csv')) if (r['object_id'],r['mode'],r['scene'])==(k,'G1','0'))
 base=json.loads(r['nominal_pose']);rng=np.random.default_rng(361219);box=[]
 for i,(x,y,yaw) in enumerate(((.300,-.281,-8),(.327,-.265,8),(.342,-.303,23),(.352,-.290,29))):
  dx,dy=rng.uniform(-.003,.003,2)
  box.append(dict(id=i,band='normal' if i<2 else 'hard',pose=[x+dx,y+dy,base[2],*b.ex.quat(b.ex.rot(yaw)@b.ex.mat(base[3:]))]))
 outline[k]=(json.loads(r['reference']),box)
 (D/'PROTOCOL.json').write_text(json.dumps(dict(object_cases=outline,heldout_object='004',heldout_scene_ids=sorted(test_ids),previous_pilot_scene_ids=sorted(pilot),families=CAND,source='depth only; known object template; no training',labels='eligible then raw lift, qualified lift with contact checks, full controlled placement'),indent=2))
 rows=[];posrows=[]
 for k,(ref,cases) in outline.items():
  ns['k']=k;w.base=b.ex.model(k);members=diversify(ref);jobs=[]
  if k=='004':
   mesh=trimesh.load_mesh(D.parents[1]/'work/t5/assets/004.obj',process=False)
   mesh_tree=cKDTree(trimesh.sample.sample_surface(mesh,24000,seed=3636)[0])
  for s in cases:
   i=s['id'];truth=np.array(s['pose'])
   if k=='004':
    try: p=register_box(depth_points(truth,f'{k}_{i}')).tolist()
    except ValueError:p=None
    group='heldout_object'
   else:
    saved=next(r for r in obs if r['object_id']==k and r['scene']==str(i) and r['mode']=='depth')
    p=json.loads(saved['estimate']);group='heldout_pose' if i in test_ids else 'training_pool'
   posrows.append(dict(object_id=k,scene=i,split=group,pose=p,center_error_mm=1000*float(np.linalg.norm(np.array(p)[:3]-truth[:3])) if p else None))
   jobs.extend((s,p,m,group) for m in members)
  with Pool(6) as pool:rr=pool.map(worker,jobs)
  rows+=rr; print(k,len(cases),len(rr),{x:sum(int(r[x] or 0) for r in rr) for x in ('plan','lift','qualified_lift','place')},flush=True)
 b.write(D/'NEW_LABELS.csv',[dict({'pitch':'','distance_m':''},**r) if 'pitch' not in r else r for r in rows])
 (D/'LOCALIZATION.json').write_text(json.dumps(posrows,indent=2))
 assert len(rows)==112 and len({(r['object_id'],r['scene'],r['family']) for r in rows})==112
