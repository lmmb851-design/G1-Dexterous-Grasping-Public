import csv,json,os,runpy
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
ns=runpy.run_path(str(R.parent/'R01_FEATURES/extract_features.py'))
sensor=ns['sensor_data'];compute=ns['compute']; G=compute.__globals__
scs=list(csv.DictReader(open(R.parent/'R01_FROZEN_BATCH/locked_test_SCENES.csv')))
out=[]; rows=[]; dx=[];dc=[];dl=[];dg=[]
for k in sorted({s['object_id'] for s in scs}):
 s=[s for s in scs if s['object_id']==k]
 rec=list(csv.DictReader(open(R/'runs'/k/'LABELS.csv')))
 assert len(rec)==210 and len({(r['scene'],r['family']) for r in rec})==210
 assert {r['scene'] for r in rec}=={q['scene_id'] for q in s}
 assert all(r['split']=='locked_test' and r['object_id']==k for r in rec)
 for i,q in enumerate(s):
  id=q['scene_id']; cand=[r for r in rec if r['scene']==id]
  assert {r['family'] for r in cand}=={'original','low','high','side_left','side_right','lighter_close','tripod'}
  for j in cand:
   rows.append(j)
   if j['plan']!='1':
    assert j['qualified_lift']=='' and j['place']=='0'
    continue
   assert j['qualified_lift'] in ('0','1')
   if (k,i) not in G['current']:
    G['current'][k,i]=sensor(R/'runs'/k/f'{k}_{id}_rgbd.npz')
   # Exactly the pre-grasp input allowlist. Outcome columns never cross the interface.
   pre={n:j[n] for n in ('object_id','scene','pose','estimate')}
   x,c,g,u=compute(pre,i,(k,i))
   dx.append(x);dc.append(c);dg.append(g);dl.append(u);out.append((id,j['family']))
  G['current'].clear();G['caches'].clear()
 print('features',k,sum(r['plan']=='1' for r in rec),flush=True)
assert len(rows)==1050 and len(out)==sum(r['plan']=='1' for r in rows)
with (R/'MASTER_TEST_LABELS.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
M=dict(x=np.asarray(dx,np.float32).reshape(-1,30),cloud_m=np.asarray(dc,np.float32).reshape(-1,256,3),local=np.asarray(dl,np.float32).reshape(-1,72),geom=np.asarray(dg,np.float32), scene=np.array([i[0] for i in out],dtype='U40'), family=np.array([i[1] for i in out],dtype='U24'))
for a in ('x','cloud_m','local','geom'):assert np.isfinite(M[a]).all()
np.savez_compressed(R/'TEST_PREGRASP.npz',**M)
np.savez_compressed(R/'cloud_input.npz',cloud_m=M['cloud_m'])

