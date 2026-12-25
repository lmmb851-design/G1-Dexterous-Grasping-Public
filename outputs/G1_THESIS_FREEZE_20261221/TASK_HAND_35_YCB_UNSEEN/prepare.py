from pathlib import Path
import json, hashlib, io, tarfile, shutil
import numpy as np, trimesh
d=Path('TASK_HAND_35_YCB_UNSEEN')
parent=Path('TASK_HAND_34_GENERATOR_PAIRED')
old=json.loads((parent/'PROTOCOL.json').read_text())
cfg=dict(bank=old['bank'],objects={},protocol='Independent unseen YCB instances. Ten frozen placements per object, five normal/five hard. Exact TASK_HAND_34 router, baseline candidate generation, frozen R01 LR, camera/localization, planner, F1 and synchronized closure. One-slot replacement only. No rerouting or tuning after tests. All rejected/failed placements retained.')
test=[('029','plate',.279),('051','large_clamp',.125),('055','baseball',.148),('058','golf_ball',.046),('061','foam_brick',.059)]
cfg['mass_source']='Arjun Kumar Singh, Benchmarks for Cloud Robotics, table 5.1, https://escholarship.org/uc/item/4dq7b3tj'
cfg['objects_excluded']=['001','002','003','004','005','006','007','008','009','010','011','012','013','014','015','016','017','018','021','022','024','025','026','036','040']
assert not ({k for k,*_ in test}&set(cfg['objects_excluded']))
for f in ['geometry.py','run.py','summarize_verified.py']:
 shutil.copyfile(parent/f,d/f)
for k,name,mass in test:
 src=d/'source'/f'{k}.tgz'
 with tarfile.open(src,'r:gz') as tar:
  candidates=[m for m in tar if m.isfile() and m.name.endswith('/google_16k/nontextured.ply')]
  assert len(candidates)==1,(k,candidates)
  mesh=trimesh.load(io.BytesIO(tar.extractfile(candidates[0]).read()),file_type='ply',process=True)
 assert len(mesh.vertices)>1000
 dims=mesh.extents
 assert np.isfinite(dims).all() and min(dims)>.002 and max(dims)<.32,dims
 mesh.apply_translation(-mesh.bounds.mean(0))
 mesh.export(d/'meshes'/f'{k}.stl')
 mesh.convex_hull.export(d/'meshes'/f'{k}_hull.stl')
 rng=np.random.default_rng(202612210035+int(k)); sc=[]
 for band,x,y in [('normal',.322,-.270),('hard',.354,-.289)]:
  for i in range(5):
   sc.append(dict(id=f'H35_{k}_{band}_{i}',band=band,x=float(x+rng.uniform(-.011,.011)),y=float(y+rng.uniform(-.011,.011)),yaw=float(rng.uniform(-24,24))))
 cfg['objects'][k]=dict(name=name,shape='scan',dims=dims.tolist(),mass=mass,scenes=sc,source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),collision='rigid convex hull, including foam')
(d/'PROTOCOL.json').write_text(json.dumps(cfg,indent=2))

