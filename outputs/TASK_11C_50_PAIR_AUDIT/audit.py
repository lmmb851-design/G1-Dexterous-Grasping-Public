import csv,json,collections
from pathlib import Path
dst=Path(__file__).resolve().parent
src=dst.parent/'TASK_11A_REVO_BENCH'/'REPEAT.csv'
data={}
for r in csv.DictReader(src.open()):
 k=(r['object_id'],r['scene'],r['mode'])
 assert k not in data
 data[k]=r
pairs=sorted({k[:2] for k in data})
assert len(data)==100 and len(pairs)==50
stages={'ik_0':'IK_pregrasp','ik_1':'IK_approach','ik_2':'IK_lift','ik_3':'IK_carry','ik_4':'IK_lower','ik_5':'IK_withdraw'}
out=[]
for key in pairs:
 a,b=[data[(*key,m)] for m in ('bench','G1')]
 for f in ('reference','seed','true_pose','nominal_pose','offset_x_mm','offset_y_mm','yaw_error_deg'):
  assert json.loads(a[f])==json.loads(b[f]),(key,f)
 if b['Y2']=='1':cat='Y2_pass'
 elif b['executed']=='0' and b['reason'] in stages:cat='IK_reject'
 elif b['executed']=='0' and b['reason'].startswith('collision:'):cat='planning_collision'
 elif b['executed']=='1' and b['reason']=='unexpected_collision':cat='execution_collision'
 elif b['executed']=='1' and b['reason']=='lift_or_hold':cat='lift_or_hold'
 else:cat='unclassified'
 row=dict(object_id=key[0],scene=key[1],G1_Y2_category=cat,G1_IK_stage=stages.get(b['reason'],''))
 for label,r in [('bench',a),('G1',b)]:
  for f in ('seed','Y1','Y2','Y3','Y4','full_hold2','reason','executed','ik_success','planning_pass','first_hit_pair','slip_hold_mm','slip_carry_mm','max_lift_clearance_mm'):
   row[label+'_'+f]=r[f]
 out.append(row)
with (dst/'PAIR_AUDIT.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
for o in ('002','004','008','010','021','all'):
 rs=[r for r in out if o=='all' or r['object_id']==o]
 print(o,dict(collections.Counter(r['bench_Y2']+r['G1_Y2'] for r in rs)),dict(collections.Counter(r['G1_Y2_category'] for r in rs)))
print('bench_pass_g1_fail',dict(collections.Counter(r['G1_Y2_category'] for r in out if (r['bench_Y2'],r['G1_Y2'])==('1','0'))))
print('IK stage',dict(collections.Counter(r['G1_IK_stage'] for r in out if r['G1_IK_stage'])))
