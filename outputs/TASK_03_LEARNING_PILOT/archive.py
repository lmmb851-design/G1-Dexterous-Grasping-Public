"""Replay the optional first nominal trajectory under each physics group. No training rows added."""
from generate import *
if __name__=='__main__':
 jobs,_,_=manifest()
 rec={(r['trial_id'],r['group']):r for name in ('sample','numeric') for r in map(json.loads,open(f'runs/{name}.jsonl'))}
 check=[]
 for job in jobs:
  uid,mode,_,*rest=job
  if not uid.endswith('_000_0'):continue
  for g in ('P0','P1','P2'):
   orig=rec[uid,g]
   r=task((uid,mode,g,*rest))
   for key in r:
    assert orig[key]==r[key],(uid,key)
   check.append(dict(trial_id=uid,group=g,executed=r['executed'],exact_match=1))
 pd.DataFrame(check).to_csv('TABLES/archive_check.csv',index=False)
