"""Aggregate frozen repetitions and matched G0 without treating repeated trials as search."""
import csv,json
from pathlib import Path
from statistics import median
from collections import Counter

OUT=Path(__file__).resolve().parent

def read(p):return list(csv.DictReader(open(p)))
def write(p,rows):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    ref=read(OUT/'REPEAT.csv');g0=read(OUT/'G0_MATCHED.csv')
    search=read(OUT/'SEARCH.csv');best=json.load(open(OUT/'BEST.json'))
    assert len(ref)==len(g0)==100
    keys=('object_id','scene','mode')
    a={tuple(r[k] for k in keys):r for r in ref}
    b={tuple(r[k] for k in keys):r for r in g0}
    assert len(a)==len(b)==100 and a.keys()==b.keys()
    for key in a:
        for f in ('seed','true_pose','nominal_pose','offset_x_mm','offset_y_mm','yaw_error_deg'):
            assert a[key][f]==b[key][f],(key,f)
    for r in ref:
        other=a[(r['object_id'],r['scene'],'bench' if r['mode']=='G1' else 'G1')]
        assert r['reference']==other['reference'] and r['true_pose']==other['true_pose']
    assert len({(r['object_id'],r['trial']) for r in search})==len(search)==165
    result=[]
    for k in sorted(best):
        for method,records in [('G0',g0),('reference',ref)]:
            for mode in ('bench','G1'):
                rs=[r for r in records if r['object_id']==k and r['mode']==mode]
                e=[r for r in rs if r['executed']=='1']
                def med(f):return median(float(r[f]) for r in e if r.get(f,'')) if any(r.get(f,'') for r in e) else ''
                result.append(dict(object_id=k,method=method,mode=mode,n=len(rs),executed=len(e),
                                   ik_success_n=sum(r['ik_success']=='1' for r in rs) if mode=='G1' else '',
                                   planning_pass_n=sum(r['planning_pass']=='1' for r in rs) if mode=='G1' else '',
                                   **{f'{y}_n':sum(r[y]=='1' for r in rs) for y in ('Y1','Y2','Y3','Y4','full_hold2','full_action')},
                                   Y2_conditional_pct=100*sum(r['Y2']=='1' for r in rs)/len(e) if e else '',
                                   median_palm_position_error_mm=med('hold_pos_error_mm'),median_palm_orientation_error_deg=med('hold_rot_error_deg'),
                                   median_hold_support_N=med('hold_support_N'),median_slip_hold_mm=med('slip_hold_mm'),
                                   self_pre_n=sum(r['self_pre']=='1' for r in e),deep_pre_n=sum(r['deep_pre']=='1' for r in e),
                                   deep_any_n=sum(r['deep_any']=='1' for r in e),reasons=json.dumps(dict(Counter(r['reason'] for r in rs)),ensure_ascii=False)))
    write(OUT/'SUMMARY.csv',result)
    for r in result:
        print(r['object_id'],r['method'],r['mode'],r['ik_success_n'],r['planning_pass_n'],r['Y2_n'],r['full_hold2_n'],r['Y3_n'],r['Y4_n'],r['full_action_n'])
if __name__=='__main__':main()
