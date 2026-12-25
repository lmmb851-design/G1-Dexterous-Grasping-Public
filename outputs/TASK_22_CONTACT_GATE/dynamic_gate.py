from pathlib import Path
import sys,json,csv,collections
from multiprocessing import Pool
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d.parent/'TASK_11A_REVO_BENCH'))
import run as b
import numpy as np
def verify(job):
 k,c,e=job
 r,_=b.simulate(k,c['pose'],np.array(e),np.array(e),'bench')
 # Y1 depends solely on samples up to lift initiation. Do not use any post-lift flag or outcome for ranking.
 return int(r['Y1'])
def play(job):
 k,c,e,t=job
 if c is None:return (0,0,0,0,'no_candidate')
 r,_=b.simulate(k,c['pose'],np.array(t),np.array(e),'bench')
 bad=bool(r.get('deep_any',0) or r.get('self_any',0))
 return int(r['Y1']),int(r['Y2']),int(r['Y2'] and not bad),int(r['Y4'] and not bad),r['reason']
def read(p):return json.loads(p.read_text())
if __name__=='__main__':
 old=d.parent/'TASK_21_CMAP_REVO_BENCH';hot=d.parent/'TASK_21B_CMAP_HOTSPOT_REVO_BENCH'
 cases=read(old/'SCENES.json');oo=read(old/'FROZEN.json')['bags'];hh=read(hot/'FROZEN.json')['bags']
 jobs=[];banks={}
 for k in ('002','010'):
  b.ex.model(k);b.rig_model(k)
  banks[k]=[dict(c,id=f'{name}/{j}') for name,x in (*oo[k].items(),('hotspot',hh[k]['network'])) for j,c in enumerate(x['all'])]
 for s in cases:
  k=s['object_id']
  jobs.extend((k,c,s['estimate']) for c in banks[k])
 # Nominal input only: actual perturbations are not used until all choices are saved.
 with Pool(6) as p: ok=p.map(verify,jobs)
 selections=[];trials={}
 for i,s in enumerate(cases):
  k,j=s['object_id'],s['scene'];bank=banks[k]
  yes=[c for c,flag in zip(bank,ok[i*15:(i+1)*15]) if flag]
  g=lambda c:(c['rms_mm'],c['id'])
  h=lambda c:(-c['score_mean_percentile'],*g(c))
  arms={'ungated_geometry':min(bank,key=g),'nominal_grip_geometry':min(yes,key=g,default=None),'nominal_grip_heat':min(yes,key=h,default=None)}
  selections.append(dict(object_id=k,scene=j,eligible=[c['id'] for c in yes],choices={m:c['id'] if c else None for m,c in arms.items()}))
  for m,c in arms.items():trials[k,j,m]=(k,c,s['estimate'],s['truth'])
 (d/'DYNAMIC_SELECTION.json').write_text(json.dumps(selections,indent=2))
 with Pool(6) as p: rr=p.map(play,trials.values())
 rows=[dict(object_id=k,scene=j,method=m,opposition=a,raw_lift=l,credible_lift=u,place=v,reason=w) for (k,j,m),(a,l,u,v,w) in zip(trials,rr)]
 b.write(d/'DYNAMIC_PAIRED.csv',rows)
 for k in ('all','002','010'):
  for m in ('ungated_geometry','nominal_grip_geometry','nominal_grip_heat'):
   a=[x for x in rows if x['method']==m and (k=='all' or k==x['object_id'])]
   print(k,m,len(a),[sum(x[y] for x in a) for y in ('opposition','raw_lift','credible_lift','place')],dict(collections.Counter(x['reason'] for x in a)),flush=True)
