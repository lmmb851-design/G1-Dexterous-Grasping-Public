from pathlib import Path
import csv,importlib.util,json,collections
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent
S=D.parent/'TASK_26_WAIST_DYNAMIC/run.py'
ns=dict(__file__=str(S))
exec(compile(S.read_text().split("if __name__=='__main__':")[0],str(S),'exec'),ns)
w=ns['w'];cache=w.p.init();b=w.p.b;ns['b']=b;w.b=b;k='002';w.base=b.ex.model(k)
ns['D']=D
# Keep Revo, right arm, table, contacts, and limit/force settings unchanged.
original=b.build_xml
def build(k):
 tree=original(k)
 for name,angle,axis in (('left_shoulder_pitch_link',35,'y'),('left_shoulder_roll_link',30,'x')):
  e=tree.getroot().find(f".//body[@name='{name}']")
  if PARK:
   q=np.fromstring(e.get('quat','1 0 0 0'),sep=' ')
   result=Rotation.from_quat(q,scalar_first=True)*Rotation.from_euler(axis,angle,degrees=True)
   e.set('quat',b.vec(result.as_quat(scalar_first=True)))
 return tree
src=D.parent/'TASK_25_WAIST_STATIC_GATE'
p=json.loads((src/'PROTOCOL.json').read_text())['data']['hard'];c=p['bank'][0]['c'];ns['c']=c
scenes=[int(r['scene']) for r in csv.DictReader(open(src/'PAIRED.csv')) if r['band']=='hard' and r['method']=='preset' and r['place']=='1']
assert len(scenes)==3
(D/'PROTOCOL.json').write_text(json.dumps(dict(scenes=scenes,park={'left_shoulder_pitch_deg':35,'left_shoulder_roll_deg':30},notes='Only prepositioned left arm changed; no moving left arm or balance controller. Same right arm command and 20 deg waist trajectory.'),indent=2))
all=[]
for scene in scenes:
 e=np.array(p['cases'][scene]['pose'])
 m=w.model(0,20);cmd,why,_=cache['arm_plan'](m,e,c,*b.pose_world(e,c));assert not why
 for PARK in (False,True):
  b.build_xml=build
  label='parked' if PARK else 'original'
  try:r=ns['trial'](scene,e,cmd,'from_upright')
  finally:b.build_xml=original
  (D/f'{scene}_from_upright.npz').rename(D/f'{scene}_{label}.npz')
  b.build_xml=build
  try:m=ns['make']()
  finally:b.build_xml=original
  z=np.load(D/f'{scene}_{label}.npz')
  for key in ('preface_contacts','contacts'):
   a=z[key];hits=np.flatnonzero(a[:,13]>0)
   if hits.size:
    g,h=a[hits[0],13:15].astype(int)-1
    r[key+'_first']=m.body(int(m.geom_bodyid[g])).name+'+'+m.body(int(m.geom_bodyid[h])).name
   else:r[key+'_first']=''
  r['mode']=label;all.append(r);print(r,flush=True)
b.write(D/'PAIRED.csv',all)
assert all[0]['preface_contacts_first']=='scene_task2_table+left_wrist_yaw_link'
for name in ('original','parked'):
 rr=[r for r in all if r['mode']==name]
 print(name,{x:sum(r[x] for r in rr) for x in ('collision_during_preface','lift','raw_place','qualified')},flush=True)
