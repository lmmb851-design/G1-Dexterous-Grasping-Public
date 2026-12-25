from freeze import *
d=pd.DataFrame(map(json.loads,open('runs/sample.jsonl')))
d=d[d.trial_id.str.endswith('_0') & (d.trial_id.str[4:7].astype(int)<20)]
assert len(d)==d.trial_id.nunique()==100
v=d.groupby('object_id')[['executed','Y2','Y3','Y4','peak5','long5','deep_pre','self_pre','wrist_pre','vel_pre']].sum()
print(v.to_string());print(d.failure_reason.value_counts())
v.to_csv('TABLES/pilot.csv')
ok=d.executed.sum()>=60 and d.Y2.nunique()==2 and d.long5.mean()<=.05 and v.executed.min()>=8
Path('TABLES/pilot.json').write_text(json.dumps(dict(passed=bool(ok))))
