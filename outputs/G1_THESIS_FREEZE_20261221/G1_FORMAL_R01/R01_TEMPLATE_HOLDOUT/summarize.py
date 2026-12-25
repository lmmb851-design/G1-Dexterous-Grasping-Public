import csv,collections as cl, json,sys
from pathlib import Path
import numpy as np
R=Path.cwd()
if not all((R/f'FOLD_{i}/summary.csv').is_file() for i in (1,2,3)):raise SystemExit('wait until three folds complete')
cfg=json.loads((R/'PROTOCOL.json').read_text())
N=[np.load(p,allow_pickle=False) for p in [R/f'FOLD_{i}_MASK.npz' for i in (1,2,3)]]
assert sum(int(n['val'].sum()) for n in N)==1128
assert not np.any(sum(n['val'].astype(int) for n in N)>1)
for n,expected in zip(N,cfg['rows']):
 assert n['fit'].sum()==expected['fit'] and n['val'].sum()==expected['test']
records=[]
for j in (1,2,3):
 q=R/f'FOLD_{j}'
 assert sum(1 for _ in open(q/'curves.csv'))==801
 assert len(list((q/'weights').glob('*.pt')))==10
 with open(q/'per_scene.csv') as f:
  rr=list(csv.DictReader(f))
 assert len(rr)==192*12 and len({(r['method'],r['seed'],r['scene_id']) for r in rr})==len(rr)
 for r in rr:
  r['fold']=j
  for k in ('top1_lift','top1_place','oracle_lift','oracle_place'):r[k]=float(r[k])
  r['eligible']=int(r['eligible']);r['rank']=float(r['rank']) if r['rank'] else None
  records.append(r)
def met(rr,prefix=''):
 rk=[r['rank'] for r in rr if r['rank'] is not None]
 out={prefix+'rank':float(np.mean(rk)) if rk else None}
 for k in ('top1_lift','top1_place','oracle_lift','oracle_place'):
  out[prefix+k]=float(np.mean([r[k] for r in rr])) if rr else None
 for k in ('lift','place'):
  out[prefix+'gap_'+k]=(out[prefix+'oracle_'+k]-out[prefix+'top1_'+k]) if rr else None
 return out
def stats(vals):
 v=[float(i) for i in vals if i is not None]
 return (float(np.mean(v)),float(np.std(v,ddof=1)) if len(v)>1 else None) if v else (None,None)
def write(p,ls):
 with open(p,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(ls[0]));w.writeheader();w.writerows(ls)
motions=['C','E','D','F']
summ=[];allseed=[];deltas=[]
for j in ('ALL',1,2,3):
 for ob in ('ALL',*sorted({r['object_id'] for r in records})):
  selected=[r for r in records if (j=='ALL' or r['fold']==j) and (ob=='ALL' or r['object_id']==ob)]
  for g in motions:
   rr=[r for r in selected if r['method']==g]
   ss=sorted({r['seed'] for r in rr})
   r0=[r for r in rr if r['seed']==ss[0]]
   out=dict(fold=j,obj=ob,method=g,scenes=len(r0),multiple=sum(r['eligible']>=2 for r in r0),nonempty=sum(r['eligible']>0 for r in r0),mixed=sum(r['rank'] is not None for r in r0),seeds=len(ss))
   current=[]
   for s in ss:
    r1=[r for r in rr if r['seed']==s]
    mm={**met(r1),**met([r for r in r1 if r['eligible']>=2],'multi_')}
    current.append(mm);allseed.append(dict(fold=j,obj=ob,method=g,seed=s,**mm))
   for m in current[0]:
    out[m+'_mean'],out[m+'_sd']=stats([row[m] for row in current])
   summ.append(out)
 for g1,g2 in [('C','E'),('D','F')]:
  ix={r['seed']:r for r in allseed if r['fold']==j and r['obj']=='ALL' and r['method']==g1}
  for r in allseed:
   if (r['fold'],r['obj'],r['method'])!=(j,'ALL',g2):continue
   base=ix[r['seed']]
   deltas.append(dict(fold=j,comparison=g2+'-'+g1,seed=r['seed'],**{k:r[k]-base[k] for k in ('rank','top1_lift','top1_place','multi_rank','multi_top1_lift','multi_top1_place')}))
write('SUMMARY.csv',summ);write('PER_SEED.csv',allseed);write('PAIRED_DELTAS.csv',deltas)
for r in summ:
 if r['obj']=='ALL':
  print(r['fold'],r['method'],r['scenes'],r['multiple'],r['mixed'],*[round(r[k]*100,2) if r[k] is not None else None for k in ('rank_mean','top1_lift_mean','top1_place_mean','oracle_lift_mean','oracle_place_mean','gap_lift_mean','gap_place_mean','top1_place_sd','multi_top1_place_mean')])
for g in ('E-C','F-D'):
 for k in ('rank','top1_lift','top1_place'):
  dd=[d[k]*100 for d in deltas if d['fold']=='ALL' and d['comparison']==g]
  print(g,k,'paired values (pp)',[round(v,2) for v in dd])

