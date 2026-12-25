from pathlib import Path
import json, hashlib, io, tarfile
import numpy as np, trimesh
d=Path('TASK_HAND_34_GENERATOR_PAIRED')
s=Path('TASK_HAND_13_YCB_BLIND')
g=Path('G1_FORMAL_R01/R01_FINAL_TEST')
y=Path('G1_repro_20261219/outputs/TASK_52_UNEVALUATED_OBJECTS/source')
old=json.loads((s/'PROTOCOL.json').read_text())
cfg=dict(bank=old['bank'],objects={},protocol='New poses on four previously studied YCB instances; fixed visually localized template versus replacing lighter_close with one frozen depth-geometry routed candidate. Shared seven-slot budget, same F1, synchronized closure schedule, camera/localization and planner, same frozen R01 base LR scoring. No tuning after evaluation. Paired holdout of placements, not of instances.')
assets=[('007','tuna',y/'007_tuna_fish_can.tgz',.171),('012','strawberry',g/'source_assets/012.tgz',.018),('014','lemon',y/'014_lemon.tgz',.029),('015','peach',s/'source/015_peach.tgz',.033)]
for k,name,src,mass in assets:
 with tarfile.open(src,'r:gz') as tar:
  candidates=[m for m in tar if m.isfile() and m.name.endswith('/google_16k/nontextured.ply')]
  assert len(candidates)==1,(k,candidates)
  mesh=trimesh.load(io.BytesIO(tar.extractfile(candidates[0]).read()),file_type='ply',process=True)
 assert len(mesh.vertices)>1000
 dims=mesh.extents
 mesh.apply_translation(-mesh.bounds.mean(0))
 mesh.export(d/'meshes'/f'{k}.stl')
 mesh.convex_hull.export(d/'meshes'/f'{k}_hull.stl')
 rng=np.random.default_rng(202612210034+int(k))
 sc=[]
 for band,x,y in [('normal',.322,-.270),('hard',.354,-.289)]:
  for i in range(3):
   sc.append(dict(id=f'H34_{k}_{band}_{i}',band=band,x=float(x+rng.uniform(-.011,.011)),y=float(y+rng.uniform(-.011,.011)),yaw=float(rng.uniform(-24,24))))
 cfg['objects'][k]=dict(name=name,shape='scan',dims=dims.tolist(),mass=mass,scenes=sc,source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),collision='convex hull')
(d/'PROTOCOL.json').write_text(json.dumps(cfg,indent=2))
p=(s/'run.py').read_text().replace('staged=routing[\'stage\']','staged=False')
assert 'staged=False' in p
p=p[:p.index('def run(job):')]+"""def run(job):
 return {'pitch':'','distance_m':'',**g['worker'](job),'object_id':key}
"""+p[p.index('with Pool(2)'):]
(d/'run.py').write_text(p)
(d/'geometry.py').write_bytes((s/'geometry.py').read_bytes())
p=(s/'summarize.py').read_text()
p=p[:p.index(' replay={}')] + ' replay={}\n' + p[p.index(' for i,test in enumerate(a):'):]
p=p.replace("chosen=(route if route in ff else sel) if group=='expanded' else sel","chosen=sel")
p=p.replace("policy_pick=chosen,policy_place=place(chosen),policy_lift=lift(chosen),","")
p=p.replace("'lr_place','policy_place','lr_lift','policy_lift'","'lr_place','lr_lift'")
(d/'summarize.py').write_text(p)

