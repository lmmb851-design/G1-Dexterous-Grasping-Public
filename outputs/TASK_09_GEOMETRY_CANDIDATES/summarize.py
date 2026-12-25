"""Rank by frozen nominal C-LR scores only, then derive scene and condition metrics."""
import csv
import json
from pathlib import Path
from statistics import mean, median
from collections import Counter, defaultdict
import sys
import random

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
T5=ROOT/'outputs/TASK_05_FINAL_PILOT'


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def write(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader();writer.writerows(rows)


def main(split):
    rows=read(OUT/f'{split}_results.csv')
    candidates=read(OUT/f'{split}_candidates.csv')
    times=read(OUT/f'{split}_generation.csv')
    index={(r['object_id'],r['scene'],r['method'],r['slot'],r['mm']):r for r in rows}
    assert len(index)==len(rows)==len(candidates)*2
    groups=defaultdict(list)
    for r in candidates:groups[r['object_id'],r['scene'],r['method']].append(r)
    assert all(len(g)==20 for g in groups.values())
    paired_checks=0
    for r in rows:
        if r['method']!='G0':continue
        g2=index[r['object_id'],r['scene'],'G2',r['slot'],r['mm']]
        assert r['direction_deg']==g2['direction_deg']
        if r['executed']==g2['executed']=='1':
            assert r['initial_hash']==g2['initial_hash']
            assert r['hand_control_hash']==g2['hand_control_hash']
            paired_checks+=1
    print('paired initial/control hashes verified',paired_checks)
    hist_choices={(r['object_id'],r['scene']):r['choice'] for r in read(T5/'choices.csv') if r['variant']=='primary' and r['method']=='C-LR' and r['rep']=='0'}
    hist_pool={r['candidate']:r['pool']=='True' for r in read(T5/'candidates.csv')}
    hist={}
    if split=='dev':
        for fn in ('primary.jsonl','accept.jsonl'):
            for line in (ROOT/'work/TASK_05_PRIMARY_TAKEOVER'/fn).open():
                r=json.loads(line);hist[tuple(r[:5])]=r
    # Nominal planner eligibility plus frozen score only. No use of Y labels.
    scene_rows=[]
    choices=[]
    checked=0
    for (k,j,method),group in sorted(groups.items()):
        eligible=[r for r in group if index[k,j,method,r['slot'],'0']['executed']=='1']
        choice=min(eligible,key=lambda r:(-float(r['score']),float(r['angle']),r['candidate'])) if eligible else None
        choices.append(dict(object_id=k,scene=j,method=method,generated_slots=sum(r['generated']=='1' for r in group),
                            nominal_planning_pass_n=len(eligible),selected_candidate=choice['candidate'] if choice else '',
                            selected_score=choice['score'] if choice else ''))
        if split=='dev' and method=='G0':
            assert choice is not None and choice['candidate']==hist_choices[k,j],(k,j,choice,hist_choices[k,j])
            for c in group:
                assert (index[k,j,method,c['slot'],'0']['executed']=='1')==hist_pool[c['candidate']]
        for mm in ('0','5'):
            values=[index[k,j,method,r['slot'],mm] for r in group]
            executed=[r for r in values if r['executed']=='1']
            selected=index[k,j,method,choice['slot'],mm] if choice else None
            if split=='dev' and method=='G0':
                for r in values:
                    prev=hist.get((k,j,r['candidate'],int(mm),int(r['direction_deg'])))
                    if prev is not None:
                        assert int(r['executed'])==prev[5]
                        assert all(int(r[y])==(prev[i] or 0) for y,i in [('Y2',6),('Y3',7),('Y4',8)])
                        checked+=1
            y2=sum(r['Y2']=='1' for r in values)
            scene_rows.append(dict(object_id=k,scene=j,method=method,mm=mm,generated_slots=sum(r['generated']=='1' for r in values),
                                   executed_n=len(executed),Y1_n=sum(r['Y1']=='1' for r in values),Y2_n=y2,
                                   Y3_n=sum(r['Y3']=='1' for r in values),opposition_n=sum(float(r['min_opposition_N'])>.1 for r in executed),oracle_has_Y2=int(y2>0),
                                   nominal_selected_candidate=choice['candidate'] if choice else '',
                                   first_executed=int(selected is not None and selected['executed']=='1'),
                                   first_Y1=int(selected is not None and selected['Y1']=='1'),
                                   first_Y2=int(selected is not None and selected['Y2']=='1'),
                                   first_Y3=int(selected is not None and selected['Y3']=='1'),
                                   first_opposition=int(selected is not None and selected['executed']=='1' and float(selected['min_opposition_N'])>.1),
                                   first_support_ratio=selected.get('rise_support_ratio','') if selected else '',
                                   first_self_pre=selected.get('self_pre','') if selected else '',
                                   first_deep_pre=selected.get('deep_pre','') if selected else '',
                                   support_median=median(float(r['rise_support_ratio']) for r in executed) if executed else '',
                                   self_pre_n=sum(r['self_pre']=='1' for r in executed),
                                   deep_pre_n=sum(r['deep_pre']=='1' for r in executed),
                                   planning_ms_sum=sum(float(r['planning_ms']) for r in values)))
    write(OUT/f'{split}_choices.csv',choices)
    write(OUT/f'{split}_scene_results.csv',scene_rows)
    if split=='dev':print('G0 archived label matches',checked)
    summary=[]
    objects=sorted(set(r['object_id'] for r in rows))
    for method in ('G0','G2'):
        for obj in ['all',*objects]:
            for mm in ('all','0','5'):
                rr=[r for r in rows if r['method']==method and (obj=='all' or r['object_id']==obj) and (mm=='all' or r['mm']==mm)]
                ss=[r for r in scene_rows if r['method']==method and (obj=='all' or r['object_id']==obj) and (mm=='all' or r['mm']==mm)]
                tt=[r for r in times if r['method']==method and (obj=='all' or r['object_id']==obj)]
                exe=[r for r in rr if r['executed']=='1']
                gen=sum(r['generated']=='1' for r in rr)
                first=sum(r['first_Y2'] for r in ss)
                oracle=sum(r['oracle_has_Y2'] for r in ss)
                n=len(rr)
                scene_map=defaultdict(list)
                for r in ss:scene_map[r['object_id'],r['scene']].append(r)
                out=dict(method=method,object_id=obj,mm=mm,scene_condition_n=len(ss),unique_scenes=len(scene_map),
                         candidate_slots=n,generated_slots=gen,generated_pct=100*gen/n,
                         planning_pass_n=len(exe),planning_pass_pct=100*len(exe)/n,
                         first_Y2_n=first,first_Y2_pct=100*first/len(ss),
                         oracle_scene_condition_n=oracle,oracle_scene_condition_pct=100*oracle/len(ss),
                         oracle_unique_scene_n=sum(any(x['oracle_has_Y2'] for x in g) for g in scene_map.values()),
                         first_unique_scene_n=sum(any(x['first_Y2'] for x in g) for g in scene_map.values()),
                         first_executed_n=sum(x['first_executed'] for x in ss),
                         first_Y1_n=sum(x['first_Y1'] for x in ss),
                         first_opposition_n=sum(x['first_opposition'] for x in ss),
                         opposition_n=sum(float(r['min_opposition_N'])>.1 for r in exe),
                         first_support_median=median([float(r['first_support_ratio']) for r in ss if r['first_support_ratio']!='']) if any(r['first_support_ratio']!='' for r in ss) else '',
                         support_median=median(float(r['rise_support_ratio']) for r in exe) if exe else '',
                         self_pre_n=sum(r['self_pre']=='1' for r in exe),
                         deep_pre_n=sum(r['deep_pre']=='1' for r in exe),
                         generation_ms_mean_scene=mean(float(r['generation_ms']) for r in tt),
                         planning_ms_mean_generated=mean(float(r['planning_ms']) for r in rr if r['generated']=='1') if gen else '',
                         planning_ms_sum=sum(float(r['planning_ms']) for r in rr))
                out['opposition_pct_all']=100*out['opposition_n']/n
                out['opposition_pct_executed']=100*out['opposition_n']/len(exe) if exe else ''
                out['self_pre_pct_executed']=100*out['self_pre_n']/len(exe) if exe else ''
                out['deep_pre_pct_executed']=100*out['deep_pre_n']/len(exe) if exe else ''
                for y in ('Y1','Y2','Y3','Y4'):
                    count=sum(r[y]=='1' for r in rr);out[y+'_n']=count;out[y+'_pct_all']=100*count/n
                    out[y+'_pct_executed']=100*count/len(exe) if exe else ''
                summary.append(out)
    write(OUT/f'{split}_summary.csv',summary)
    by={(r['object_id'],r['scene'],r['mm'],r['method']):r for r in scene_rows}
    paired=[]
    for k,j,mm in sorted({(r['object_id'],r['scene'],r['mm']) for r in scene_rows}):
        a,b=by[k,j,mm,'G0'],by[k,j,mm,'G2']
        paired.append(dict(object_id=k,scene=j,mm=mm,G0_first_Y2=a['first_Y2'],G2_first_Y2=b['first_Y2'],
                           G0_oracle_has_Y2=a['oracle_has_Y2'],G2_oracle_has_Y2=b['oracle_has_Y2'],
                           first_delta=b['first_Y2']-a['first_Y2'],coverage_delta=b['oracle_has_Y2']-a['oracle_has_Y2']))
    write(OUT/f'{split}_paired_scene.csv',paired)
    if split=='validation':
        # Conditional on these five object instances, resample complete new scene
        # clusters within each object; two offsets always move together.
        strata=defaultdict(lambda:defaultdict(list))
        for r in paired:strata[r['object_id']][r['scene']].append(r)
        rng=random.Random(90518)
        draws={'first_delta':[],'coverage_delta':[]}
        for _ in range(10000):
            sample=[]
            for groups0 in strata.values():
                values=list(groups0.values())
                for __ in values:sample.extend(rng.choice(values))
            for metric in draws:
                draws[metric].append(100*sum(r[metric] for r in sample)/len(sample))
        uncertainty=[]
        for metric,values in draws.items():
            values.sort()
            uncertainty.append(dict(metric=metric,seed=90518,n_scenes=len({(r['object_id'],r['scene']) for r in paired}),
                                    delta_pp=100*sum(r[metric] for r in paired)/len(paired),
                                    ci95_low=values[250],ci95_high=values[9749],
                                    G2_only=sum(r[metric]==1 for r in paired),G0_only=sum(r[metric]==-1 for r in paired)))
        write(OUT/'validation_uncertainty.csv',uncertainty)
    for r in summary:
        if r['object_id']=='all' and r['mm']=='all':print(r)
    g0,g2=[next(r for r in summary if r['method']==m and r['object_id']=='all' and r['mm']=='all') for m in ('G0','G2')]
    if split=='dev':
        gate=g2['first_Y2_n']>g0['first_Y2_n'] or g2['oracle_scene_condition_n']>g0['oracle_scene_condition_n']
        decision=dict(gate=gate,first_G0=g0['first_Y2_n'],first_G2=g2['first_Y2_n'],
                      coverage_G0=g0['oracle_scene_condition_n'],coverage_G2=g2['oracle_scene_condition_n'],
                      missing_G2=g2['candidate_slots']-g2['generated_slots'])
        (OUT/'gate.json').write_text(json.dumps(decision,indent=2)+'\n')
        print('gate',decision)

if __name__=='__main__':main(sys.argv[1])
