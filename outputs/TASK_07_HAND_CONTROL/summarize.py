"""Recompute summaries from the frozen replay CSVs; no simulation."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, mean

OUT = Path(__file__).resolve().parent
SPLITS = ('debug','validation')
DIGITS = ('palm','thumb','index','middle','ring','pinky')


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def write(name, records):
    with (OUT/name).open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def med(records, getter):
    return median(getter(r) for r in records) if records else ''


def val(r, key):
    return float(r[key])


def main():
    rows = [r for split in SPLITS for r in read(f'{split}_F1_trials.csv')]
    cases = read('CASES.csv')
    assert len(rows)==len(cases)==132
    assert len({r['case_id'] for r in rows})==132
    assert len({(r['object_id'],r['scene']) for r in rows})==50
    assert not ({(r['object_id'],r['scene']) for r in rows if r['split']=='debug'} &
                {(r['object_id'],r['scene']) for r in rows if r['split']=='validation'})
    for r in rows:
        assert r['executed']==r['historical_executed']
        if r['executed']=='1':
            assert all(r[y]==r['historical_'+y] for y in ('Y2','Y3','Y4'))
            assert r['initial_hash']==r['historical_initial_hash']
            assert r['control_hash']==r['historical_control_hash']
        assert r['failure_reason']==r['historical_reason']

    results=[]
    for split in ('all',*SPLITS):
        for obj in ('all','002','004','008','010','021'):
            subset=[r for r in rows if (split=='all' or r['split']==split) and (obj=='all' or r['object_id']==obj)]
            executed=[r for r in subset if r['executed']=='1']
            n=len(subset)
            rec=dict(split=split,object_id=obj,F1_n=n,F1_executed=len(executed))
            for y in ('Y1','Y2','Y3','Y4'):
                count=sum(r[y]=='1' for r in subset)
                rec[f'F1_{y}_n']=count
                rec[f'F1_{y}_pct_all']=100*count/n
            rec.update(F1_self_pre_n=sum(r['self_pre']=='1' for r in executed),
                       F1_self_pre_pct_executed=100*sum(r['self_pre']=='1' for r in executed)/len(executed),
                       F1_deep_pre_n=sum(r['deep_pre']=='1' for r in executed),
                       F1_deep_pre_pct_executed=100*sum(r['deep_pre']=='1' for r in executed)/len(executed),
                       F1_hold_opposition_normal_median_N=med(executed,lambda r: val(r,'hold_thumb_N')+val(r,'hold_fingers_N')),
                       F1_peak_100ms_clamp_normal_median_N=med(executed,lambda r: val(r,'max100_N')),
                       F1_all_six_at_positive_torque_limit_95pct_n=sum(all(val(r,f'hold_sat{i}')>.95 for i in range(6)) for r in executed),
                       F2_status='not_run_geometry_stop',F2_Y2='',F2_Y3='',F2_Y4='',Y2_success_to_failure='',Y2_failure_to_success='')
            results.append(rec)
    write('F1_F2.csv',results)

    traces = defaultdict(list)
    for split in SPLITS:
        for r in read(f'{split}_F1_trace.csv'):
            if r['phase'] in ('lift','air_hold'):
                traces[r['case_id']].append(r)
    evidence=[]
    for r in rows:
        if r['executed']!='1':
            evidence.append(dict(case_id=r['case_id'],split=r['split'],object_id=r['object_id'],scene=r['scene'],role=r['role'],stage=r['stage'],max_lift_mm='',max_lift_slip_mm='',lift_hand_z_over_weight='',lift_table_over_weight='',lift_peak_sample_clearance_mm='',post_peak_end_clearance_mm='',post_peak_end_relative_slip_mm='',pre_Y2_self_contact='',geometry_causal_status='not_evaluated'))
            continue
        t=traces[r['case_id']]
        peak=max(t,key=lambda x:val(x,'clearance_mm'))
        end=t[-1]
        evidence.append(dict(case_id=r['case_id'],split=r['split'],object_id=r['object_id'],scene=r['scene'],role=r['role'],stage=r['stage'],max_lift_mm=r['max_lift_mm'],max_lift_slip_mm=r['max_lift_slip_mm'],lift_hand_z_over_weight=val(r,'lift_hand_z_N')/val(r,'weight_N'),lift_table_over_weight=val(r,'lift_table_N')/val(r,'weight_N'),lift_peak_sample_clearance_mm=peak['clearance_mm'],post_peak_end_clearance_mm=end['clearance_mm'],post_peak_end_relative_slip_mm=end['relative_slip_mm'],pre_Y2_self_contact=r['self_pre'],geometry_causal_status='contact_support_observed_mechanism_not_isolated'))
    write('failure_evidence.csv',evidence)

    distributions=[]
    for split in ('all',*SPLITS):
        group=[r for r in rows if r['executed']=='1' and (split=='all' or r['split']==split)]
        for stage in sorted(set(r['stage'] for r in group)):
            subset=[r for r in group if r['stage']==stage]
            rec=dict(split=split,stage=stage,n=len(subset),
                     median_max_lift_mm=med(subset,lambda r:val(r,'max_lift_mm')),
                     median_relative_slip_mm=med(subset,lambda r:val(r,'max_lift_slip_mm')),
                     median_weight_N=med(subset,lambda r:val(r,'weight_N')),
                     median_pre_lift_opposition_normal_N=med(subset,lambda r:val(r,'hold_thumb_N')+val(r,'hold_fingers_N')),
                     median_lift_hand_z_over_weight=med(subset,lambda r:val(r,'lift_hand_z_N')/val(r,'weight_N')),
                     median_lift_table_over_weight=med(subset,lambda r:val(r,'lift_table_N')/val(r,'weight_N')),
                     self_pre_n=sum(r['self_pre']=='1' for r in subset),
                     deep_pre_n=sum(r['deep_pre']=='1' for r in subset),
                     all_six_sat_95pct_n=sum(all(val(r,f'hold_sat{i}')>.95 for i in range(6)) for r in subset))
            for digit in DIGITS:
                rec[f'median_lift_{digit}_vertical_N']=med(subset,lambda r:mean(val(x,f'{digit}_vertical_N') for x in traces[r['case_id']] if x['phase']=='lift'))
            distributions.append(rec)
    write('force_stage_summary.csv',distributions)
    print('replay verified:',len(rows),Counter(r['stage'] for r in rows))

if __name__=='__main__':
    main()
