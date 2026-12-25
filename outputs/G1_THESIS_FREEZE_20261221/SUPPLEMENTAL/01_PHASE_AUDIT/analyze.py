import collections,csv,json,os,runpy,sys
from pathlib import Path
p=Path(sys.argv[1]).resolve()
stage=p/'outputs/TASK_32_RGBD_POSE_PAIR'
reference=Path(sys.argv[2]).resolve()
read=lambda f:list(csv.DictReader(f.open()))
ref={(x['object_id'],x['scene'],x['mode']):x for x in read(reference/'PAIRED.csv')}
entries=read(stage/'PAIRED.csv')
raw={(x['object_id'],x['scene'],x['mode']):x for x in entries}
assert set(raw)==set(ref) and len(raw)==50
diff=[(key,col,ref[key][col],row[col]) for key,row in raw.items() for col in ('plan','lift','place','reason','pitch','distance_m') if row[col]!=ref[key][col]]
print('ARCHIVE REPRODUCTION VERDICT DIFFERENCES:',diff,flush=True)
x=runpy.run_path(str(stage/'run.py'))
x['w'].p.init()
b=x['w'].p.b
np=b.np
rows=[]
for r in entries:
 if r['mode']!='depth': continue
 k=r['object_id']; i=r['scene']; plan=int(r['plan']); lift=int(r['lift']); place=int(r['place'])
 proj='TASK_30_WAIST_APPROACH_HELDOUT' if k=='002' else 'TASK_31_BOTTLE_TRANSFER'
 proto=json.loads((stage.parent/proj/'PROTOCOL.json').read_text())
 truth=np.asarray(next(z['pose'] for z in proto['cases'] if str(z['id'])==i))
 row=dict(object_id=k,scene=i,band=r['band'],localized=int(bool(r['estimate'])),plan=plan,stable_lift=lift,carry='',place=place,first_failure='localization' if not r['estimate'] else 'planning',reason=r['reason'])
 if not plan:
  rows.append(row);continue
 f=stage/f'{k}_{i}_depth_from_upright.npz'
 with np.load(f) as n:
  s=n['object_and_wrist']; contacts=n['contacts']; pre=n['preface']; pre_contact=n['preface_contacts']; waist_log=n['waist_deg_by_time']; assert len(s)==b.N==len(contacts)
 est=np.array(json.loads(r['estimate'])); target,R,v=b.pose_world(est,proto['grasp'])
 z=b.evaluate(k,s,contacts,np.zeros((b.N,5,4)),truth,est,target,R,b.wrist_path(target,v))
 assert z['Y2']==lift,(k,i,z)
 gap=b.ex.clearance(k,s[:,:7]); hand=contacts[:,1:7].sum(axis=1); table=contacts[:,0]
 dt=b.DT
 idx=lambda t:round(t/dt)
 landing=np.flatnonzero(table[idx(10.5):idx(11.4)]>.01)+idx(10.5)
 aftercarry=np.flatnonzero(table[idx(10.5):]>.01)+idx(10.5)
 first_land=aftercarry[0] if len(aftercarry) else None
 controlled=bool(len(landing) and hand[landing[0]]>.1)
 support=table[idx(14):].min()>.01
 released=hand[idx(14):].max()<.01
 end_wander=float(np.linalg.norm(s[idx(14):,:3]-s[-1,:3],axis=1).max()*1000)
 end_rotation=float(np.degrees(2*np.arccos(np.clip(abs(s[idx(14):,3:7]@s[-1,3:7]),0,1))).max())
 tilt=lambda a:float(np.degrees(np.arccos(np.clip(1-2*(a[4]**2+a[5]**2),-1,1))))
 pre_hit=bool((pre_contact[:,1:8]>.01).any())
 pre_move=float(np.linalg.norm(pre[:,:3]-truth[:3],axis=1).max()*1000)
 settle=float(waist_log[(idx(2.5)+7)//8-1,1])
 old_qualified=bool(z['Y4'] and not (z['deep_any'] or z['self_any'] or pre_hit) and pre_move<=2 and abs(settle-int(r['pitch']))<=1)
 assert int(old_qualified)==place,(k,i,settle,r,z)
 stage_failure='none' if place else 'closure' if not z['Y1'] else 'lift' if not lift else 'carry' if not z['Y3'] else 'lower_or_release' if not controlled else 'final_pose' if not(support and released and end_wander<=2 and end_rotation<=3 and z['placement_error_mm']<=30) else 'qualification'
 row.update(carry=z['Y3'],first_failure=stage_failure,controlled_landing=int(controlled),landing_s=round(first_land*dt,5) if first_land is not None else '',hand_support_at_landing_N=round(float(hand[first_land]),4) if first_land is not None else '',carry_clearance_min_mm=round(float(gap[idx(7.3):idx(10.5)].min()),4),carry_travel_mm=round(float(z['travel_mm']),4),end_displacement_from_goal_mm=round(float(z['placement_error_mm']),4),object_tilt_before_release_deg=round(tilt(s[idx(11.4)-1]),4),object_final_tilt_deg=round(tilt(s[-1]),4),end_still_displacement_mm=round(end_wander,4),end_still_rotation_deg=round(end_rotation,4),end_supported=int(support),end_released=int(released),first_release_cmd_s=11.4,retract_cmd_s=12.65,trace=str(f.relative_to(p)))
 rows.append(row)
assert len(rows)==20 and all(sum(r['object_id']==k for r in rows)==10 for k in ('002','021'))
fields=list(dict.fromkeys(y for row in rows for y in row))
with (p/'PHASE_AUDIT.csv').open('x') as a:
 w=csv.DictWriter(a,fieldnames=fields);w.writeheader();w.writerows(rows)
summary={}
for k in ('002','021'):
 rs=[r for r in rows if r['object_id']==k]
 summary[k]={s:sum(int(r[s] or 0) for r in rs) for s in ('localized','plan','stable_lift','carry','place')}
 summary[k]['first_failures']=dict(collections.Counter(r['first_failure'] for r in rs))
(p/'SUMMARY.json').write_text(json.dumps(dict(replay_verdict_differences=diff,counts=summary),indent=2))
print(json.dumps(summary,indent=2))
for r in rows:
 if not r['place']:print(r)

