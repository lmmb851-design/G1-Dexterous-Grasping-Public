"""Validate candidate completeness, split boundaries and label semantics before writing a shard."""
import argparse,csv,json
from collections import Counter,defaultdict
from pathlib import Path
def read(p):
 with Path(p).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def bit(s,n):
 if str(s) not in ('0','1'):raise ValueError(f'{n}: expected 0/1, got {s!r}')
 return int(s)
def quality(row,ex):
 if row.get('object_id')!=ex['object_id'] or row.get('role')!=ex['role'] or row.get('split')!=ex['role']:
  raise ValueError('candidate roster or split mismatch')
 if row.get('reason','').strip()=='':raise ValueError('blank reason')
 if any(k in row for k in ('test_score','oracle_success','sim_true_pose_feat','postlift_force_feature')):raise ValueError('forbidden score-time input')
 plan=bit(row.get('plan'),'plan'); lift=bit(row.get('lift'),'lift'); place=bit(row.get('place'),'place')
 if not plan:
  if lift or place or row.get('qualified_lift','') not in ('',None):raise ValueError('unexecuted attempt has a physics label')
  stage='localization' if row['reason']=='localization_failed' else 'planning'
  normalized=row['reason']
 else:
  q=bit(row.get('qualified_lift'),'qualified_lift')
  if q>lift or place>lift:raise ValueError('successful outcome inconsistent with raw lift')
  if not q:stage='lift_quality_gate' if lift else 'lift_or_hold'
  elif not place:stage='carry_or_placement'
  else:stage='complete'
  normalized=('lift_quality_gate_reject' if stage=='lift_quality_gate' and row['reason']=='ok' else (stage if stage!='complete' and row['reason']=='ok' else row['reason']))
 return dict(row,failure_stage_normalized=stage,failure_reason_normalized=normalized)
def check(expected,records,partial=False):
 roster={(x['scene_id'],x['family']):x for x in expected}
 if len(roster)!=len(expected):raise ValueError('duplicate expected key')
 used=set(); out=[]; group=defaultdict(set)
 for r in records:
  key=(r['scene_id'],r['family'])
  if key not in roster or key in used:raise ValueError(f'unknown or duplicate candidate {key}')
  row=quality(r,roster[key])
  used.add(key);group[r['scene_id']].add(r['family']);out.append(row)
 if not out:raise ValueError('empty output')
 if not partial and len(used)!=len(roster):raise ValueError('omitted candidates')
 target=defaultdict(set)
 for s,f in roster:target[s].add(f)
 for s,v in group.items():
  if len(target[s])!=7 or v!=target[s]:raise ValueError('incomplete scene '+s)
 return out
def main():
 a=argparse.ArgumentParser()
 for arg in ('expected','raw','checked'):a.add_argument(arg)
 a.add_argument('--development-only',action='store_true')
 a.add_argument('--partial',action='store_true')
 ns=a.parse_args(); exp,raw=read(ns.expected),read(ns.raw)
 if not ns.development_only and any(x.get('role') not in ('train_base','train_reserve','validation') for x in exp):raise SystemExit('live collector rejects development and locked-test rosters')
 if ns.development_only and any(x.get('role')!='development_smoke_only' for x in exp):raise SystemExit('expected a development roster')
 normalized=check(exp,raw,ns.partial)
 with Path(ns.checked).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=normalized[0].keys());w.writeheader();w.writerows(normalized)
 print(json.dumps(dict(candidates=len(normalized),stages=Counter(x['failure_stage_normalized'] for x in normalized),gate_rejects=sum(x['failure_reason_normalized']=='lift_quality_gate_reject' for x in normalized)),sort_keys=True))
if __name__=='__main__': main()
