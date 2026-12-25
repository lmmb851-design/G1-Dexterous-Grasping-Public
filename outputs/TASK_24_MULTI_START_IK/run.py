from pathlib import Path
from multiprocessing import Pool
import collections,inspect,importlib.util,json
import numpy as np
from scipy.stats import qmc
D=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('planner19',D.parent/'TASK_19_GRASP_CANDIDATE_PAIR/run.py')
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
k='002'
def case(job):
 band,s=job
 e=np.array(s['pose']);m=b.ex.model(k);b.ex.apply(m,'F1','P0')
 goal,R,v=b.pose_world(e,c)
 detail=[];picked=None
 for i,seed in enumerate(seeds):
  ns['initial']=seed;cache['capture'].clear()
  final,_=ik(m,[goal],R)
  pre,_=ik(m,[goal-v],R)
  cmd,why,_=cache['arm_plan'](m,e,c,goal,R,v)
  gap=p.geomgap(m,e,cache['capture']['Q']) if cmd is not None else None
  ok=gap is not None and gap>=2
  detail.append(dict(band=band,scene=s['id'],seed=i,endpoint=int(final is not None),pregrasp=int(pre is not None),plan=int(ok),reason=why or ('ok' if ok else 'clearance_lt_2mm')))
  if ok and picked is None:picked=(i,cmd)
 for mode,win in [('single',picked if picked and picked[0]==0 else None),('multi',picked)]:
  dd=detail[:1] if mode=='single' else detail
  rec=dict(band=band,scene=s['id'],mode=mode,endpoint=max(d['endpoint'] for d in dd),pregrasp=max(d['pregrasp'] for d in dd),plan=int(win is not None),seed=win[0] if win else '',lift=0,place=0,reason=detail[0]['reason'] if mode=='single' else 'no_plan')
  if win:
   if mode=='multi' and win[0]==0 and rows:
    rec.update({x:rows[0][x] for x in ('lift','place','reason')})
   else:
    old=b.arm_plan;b.arm_plan=lambda *_:(win[1],'',True)
    try:r,_=b.simulate(k,c,e,e,'G1')
    finally:b.arm_plan=old
    rec.update(lift=int(r['Y2']),place=int(r['Y4'] and not (r.get('deep_any') or r.get('self_any'))),reason=r['reason'])
  if mode=='single': rows=[rec]
  else: rows.append(rec)
 return rows,detail
if __name__=='__main__':
 cache=p.init();b=p.b
 src=inspect.getsource(b.ex.ik)
 old='q[:] = [-0.5, -0.4, 0, 0, 0, 0.1, 0]'
 assert src.count(old)==1
 ns=dict(b.ex.ik.__globals__);exec(src.replace(old,'q[:] = initial'),ns);ik=ns['ik'];cache['ex'].ik=ik
 m=b.ex.model(k);lo,hi=m.jnt_range[:7].T
 base=np.array([-.5,-.4,0,0,0,.1,0])
 exact=base+qmc.Halton(7,scramble=True,seed=241219).random(12)*1.4-.7
 wide=lo+.02+qmc.Halton(7,scramble=True,seed=241220).random(12)*(hi-lo-.04)
 seeds=np.vstack((base,np.clip(exact,lo+.002,hi-.002),wide))
 ds={band:json.loads((D.parent/n/'PRESET.json').read_text()) for band,n in [('normal','TASK_23_G1_NEW_POSE_PAIR'),('hard','TASK_23B_G1_EDGE_POSE_PAIR')]}
 c=ds['hard']['bank'][0]['c'];assert c==ds['normal']['bank'][0]['c']
 (D/'PROTOCOL.json').write_text(json.dumps(dict(seeds=seeds.tolist(),cases=ds,arms='original seed versus first valid among 25 ordered seeds; unchanged planner limits tolerances and grasp'),indent=2))
 with Pool(6) as pool: res=pool.map(case,[(band,s) for band,z in ds.items() for s in z['cases']])
 rows=[r for rr,_ in res for r in rr];b.write(D/'PAIRED.csv',rows);b.write(D/'ATTEMPTS.csv',[r for _,rr in res for r in rr])
 for band in ds:
  for mode in ('single','multi'):
   rr=[r for r in rows if (r['band'],r['mode'])==(band,mode)]
   print(band,mode,{x:sum(r[x] for r in rr) for x in ('endpoint','pregrasp','plan','lift','place')},collections.Counter(r['reason'] for r in rr),flush=True)
 assert [r['place'] for r in rows if r['mode']=='single']==[1]*12+[0]*12
