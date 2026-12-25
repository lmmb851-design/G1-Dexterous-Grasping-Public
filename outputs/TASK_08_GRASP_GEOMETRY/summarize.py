"""Audit archived G0 and compute fixed-angle, paired simulation summaries."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import random
from statistics import median, mean
import numpy as np
from scipy.spatial.transform import Rotation

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
T7 = ROOT/'outputs/TASK_07_HAND_CONTROL'
T5 = ROOT/'outputs/TASK_05_FINAL_PILOT'


def read(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def write(name, records):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def number(r,k):
    return float(r[k])


def med(rows,k):
    values=[number(r,k) for r in rows if r.get(k,'')!='']
    return median(values) if values else ''


def median_of(values):
    return median(values) if values else ''


def main():
    protocol={r['item']:r['value'] for r in read(OUT/'PROTOCOL.csv')}
    selected=float(protocol['selected_angle_deg'])
    archived={r['case_id']:r for split in ('debug','validation') for r in read(T7/f'{split}_F1_trials.csv')}
    assert len(archived)==132
    base={r['case_id']:r for split in ('debug','validation') for r in read(OUT/f'{split}_+0_trials.csv')}
    contact_base={(r['case_id'],r['phase']):r for split in ('debug','validation') for r in read(OUT/f'{split}_+0_contacts.csv')}
    assert base.keys()==archived.keys()
    for key,r in base.items():
        old=archived[key]
        assert r['executed']==old['executed'] and r['failure_reason']==old['failure_reason']
        if r['executed']=='1':
            for y in ('Y1','Y2','Y3','Y4','initial_hash','control_hash'):
                assert r[y]==old[y], (key,y)
            assert abs(number(r,'rise_support_ratio')-number(old,'lift_hand_z_N')/number(old,'weight_N'))<1e-12
            assert abs(number(r,'rise_table_normal_ratio')-number(old,'lift_table_N')/number(old,'weight_N'))<1e-12
    # TASK07 sample describes data already archived; the extra G0 run adds
    # precise COM, contact geometry class and full force decomposition.
    candidates={r['candidate']:r for r in read(T5/'candidates.csv')}
    scenes={(r['object_id'],r['scene']):r for r in read(T5/'scenes.csv')}
    meta=json.load(open(ROOT/'work/t5/assets/metadata.json'))
    diagnostic=[]
    for key,r in sorted(base.items()):
        c=candidates[r['candidate']]
        pose=np.array(json.loads(c['palm_relative_pose']))
        approach=np.array(json.loads(c['approach_direction']))
        sc=scenes[r['object_id'],r['scene']]
        est=np.array(json.loads(sc['estimate']))
        truth=np.array(json.loads(sc['truth']))
        est_rot=Rotation.from_quat(np.roll(est[3:],-1))
        true_rot=Rotation.from_quat(np.roll(truth[3:],-1))
        est[:2]+=.001*int(r['mm'])*np.array([np.cos(np.deg2rad(int(r['direction_deg']))),np.sin(np.deg2rad(int(r['direction_deg'])))])
        target=est[:3]+est_rot.apply(pose[:3])
        app=est_rot.apply(approach);app/=np.linalg.norm(app)
        app_xy=app.copy();app_xy[2]=0;app_xy/=np.linalg.norm(app_xy)
        true_com=truth[:3]+true_rot.apply(meta[r['object_id']]['com'])
        delta=target-truth[:3]
        rot=est_rot*Rotation.from_quat(np.roll(pose[3:],-1))
        roll,pitch,yaw=rot.as_euler('xyz',degrees=True)
        rec=dict(case_id=key,object_id=r['object_id'],scene=r['scene'],split=r['split'],role=r['role'],
                 executed=r['executed'],Y2=r['Y2'],initial_target_center_height_mm=delta[2]*1000,
                 initial_target_center_standoff_mm=-np.dot(delta,app_xy)*1000,
                 initial_target_com_height_mm=(target-true_com)[2]*1000,
                 palm_euler_roll_deg=roll,palm_euler_pitch_deg=pitch,palm_euler_yaw_deg=yaw,
                 approach_elevation_deg=np.rad2deg(np.arcsin(app[2])),
                 approach_azimuth_deg=np.rad2deg(np.arctan2(app[1],app[0])),
                 pregrasp_distance_mm=float(c['pregrasp_distance'])*1000)
        # Include phase aggregates with world-relative-to-moving-COM positions.
        for phase in ('prelift','rise','hold'):
            old=contact_base.get((key,phase),{})
            for field,value in old.items():
                if field not in ('case_id','pitch_deg','phase','object_id','split','Y2'):
                    rec[phase+'_'+field]=value
            if old:
                rel=np.array([number(old,f'palm_rel_com_{x}_mm') for x in 'xyz'])
                rec[f'{phase}_palm_com_standoff_mm']=-np.dot(rel,app_xy)
        for field in ('rise_support_ratio','rise_table_normal_ratio','rise_table_z_ratio','rise_force_balance_error_N',
                      'rise_normal_z_ratio','rise_tangent_z_ratio','rise_max_clearance_mm','rise_max_slip_mm',
                      'first_hand_contact_loss_s','first_opposition_loss_s','first_clear_liftoff_s','self_pre','deep_pre'):
            rec[field]=r.get(field,'')
        diagnostic.append(rec)
    # Union keys, because the one rejected case has no contact data.
    fields=list(dict.fromkeys(k for r in diagnostic for k in r))
    with (OUT/'baseline_geometry.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(diagnostic)
    features=['initial_target_center_height_mm','initial_target_center_standoff_mm','palm_euler_pitch_deg',
              'approach_elevation_deg','approach_azimuth_deg','prelift_palm_rel_com_z_mm','prelift_palm_com_standoff_mm',
              'prelift_opposition_cosine','prelift_opposed_contact_fraction','prelift_thumb_contact_rel_com_z_mm',
              *[f'prelift_{d}_contact_rel_com_z_mm' for d in ('index','middle','ring','pinky')],
              'prelift_touch_pad_normal_N','prelift_distal_normal_N','prelift_palm_normal_N',
              'rise_support_ratio','rise_normal_z_ratio','rise_tangent_z_ratio','rise_table_z_ratio',
              'rise_max_slip_mm','first_hand_contact_loss_s','first_opposition_loss_s']
    within=[]
    for split in ('all','debug','validation'):
        for obj in ('002','004','008','010','021'):
            for outcome in ('0','1'):
                group=[r for r in diagnostic if r['executed']=='1' and r['object_id']==obj and r['Y2']==outcome and (split=='all' or r['split']==split)]
                within.append(dict(split=split,object_id=obj,Y2=outcome,n=len(group),**{f'median_{k}':med(group,k) for k in features}))
    write('within_object.csv',within)
    # At selection time G0, two angles evaluated on debug. Validation has one fixed angle.
    pairs=[]
    for split,angles in [('debug',(-5.,5.)),('validation',(selected,))]:
        for pitch in angles:
            test=read(OUT/f'{split}_{pitch:+g}_trials.csv')
            assert len(test)==sum(r['split']==split for r in base.values())
            for g1 in test:
                g0=base[g1['case_id']]
                assert g0['split']==g1['split']==split
                for f in ('truth_hash','estimate_hash','approach_hash','position_hash'):
                    assert g0[f]==g1[f]
                if g0['executed']==g1['executed']=='1':
                    for f in ('initial_hash','hand_control_hash'):
                        assert g0[f]==g1[f]
                row=dict(case_id=g1['case_id'],split=split,object_id=g1['object_id'],scene=g1['scene'],role=g1['role'],
                         zero_scene=g1['zero_scene'],pitch_deg=pitch)
                for which,r in [('G0',g0),('G1',g1)]:
                    for f in ('executed','Y1','Y2','Y3','Y4','failure_reason','rise_support_ratio',
                              'rise_table_z_ratio','rise_normal_z_ratio','rise_tangent_z_ratio','self_pre','deep_pre',
                              'rise_max_clearance_mm','rise_max_slip_mm'):
                        row[which+'_'+f]=r.get(f,'')
                row['Y2_delta']=int(g1['Y2'])-int(g0['Y2'])
                pairs.append(row)
    write('paired_results.csv',pairs)

    summary=[]
    for split,angles in [('debug',(-5.,5.)),('validation',(selected,))]:
        for angle in angles:
            for obj in ('all','002','004','008','010','021'):
                group=[r for r in pairs if r['split']==split and r['pitch_deg']==angle and (obj=='all' or r['object_id']==obj)]
                n=len(group)
                r=dict(split=split,pitch_deg=angle,object_id=obj,n=n)
                for arm in ('G0','G1'):
                    executed=[x for x in group if x[arm+'_executed']=='1']
                    r[arm+'_planned_n']=len(executed)
                    r[arm+'_planning_pct']=100*len(executed)/n
                    for y in ('Y1','Y2','Y3','Y4'):
                        count=sum(x[arm+'_'+y]=='1' for x in group)
                        r[arm+'_'+y+'_n']=count
                        r[arm+'_'+y+'_pct']=100*count/n
                        r[arm+'_'+y+'_cond_pct']=100*count/len(executed) if executed else ''
                    r[arm+'_support_median_executed']=med(executed,arm+'_rise_support_ratio')
                    for f in ('self_pre','deep_pre'):
                        r[arm+'_'+f+'_n']=sum(x[arm+'_'+f]=='1' for x in executed)
                        r[arm+'_'+f+'_pct_executed']=100*r[arm+'_'+f+'_n']/len(executed) if executed else ''
                both=[x for x in group if x['G0_executed']==x['G1_executed']=='1']
                r.update(Y2_failure_to_success=sum(x['Y2_delta']==1 for x in group),
                         Y2_success_to_failure=sum(x['Y2_delta']==-1 for x in group),
                         Y2_delta_pp=100*sum(x['Y2_delta'] for x in group)/n,
                         jointly_executed=len(both),
                         paired_support_delta_median=median_of([number(x,'G1_rise_support_ratio')-number(x,'G0_rise_support_ratio') for x in both]))
                zero=defaultdict(list)
                for x in group:
                    if x['zero_scene']=='1':zero[x['object_id'],x['scene']].append(x)
                r.update(zero_scene_n=len(zero),zero_scene_improved=sum(any(x['G1_Y2']=='1' for x in z) and not any(x['G0_Y2']=='1' for x in z) for z in zero.values()))
                summary.append(r)
    write('SUMMARY.csv',summary)
    # Scene-cluster bootstrap (fixed instances and difficulty; resample scenes).
    final=[r for r in pairs if r['split']=='validation']
    clusters=defaultdict(lambda:defaultdict(list))
    for r in final:
        clusters[r['object_id'],int(r['scene'])//5][r['scene']].append(r)
    rng=random.Random(80713)
    draws=[]
    for _ in range(10000):
        totals=[]
        for scenes0 in clusters.values():
            values=list(scenes0.values())
            for __ in values:totals.extend(rng.choice(values))
        draws.append(100*sum(r['Y2_delta'] for r in totals)/len(totals))
    draws.sort()
    write('scene_uncertainty.csv',[dict(split='validation',seed=80713,n_scenes=sum(map(len,clusters.values())),n_cases=len(final),
                                        delta_pp=100*sum(r['Y2_delta'] for r in final)/len(final),
                                        ci95_lower=draws[250],ci95_upper=draws[9749],
                                        resampling='scene clusters within object and difficulty; conditional on five instances')])
    for r in summary:
        if r['object_id']=='all':
            print(r)
    print('force audit maxima',max(abs(number(r,'rise_table_normal_ratio')-number(r,'rise_table_z_ratio')) for r in base.values() if r['executed']=='1'),
          max(number(r,'rise_force_balance_error_N') for r in base.values() if r['executed']=='1'))


if __name__=='__main__':
    main()
