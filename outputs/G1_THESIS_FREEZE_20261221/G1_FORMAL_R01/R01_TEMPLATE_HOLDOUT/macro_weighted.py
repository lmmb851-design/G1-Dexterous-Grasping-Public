import csv,collections as c
from pathlib import Path
from statistics import mean,stdev
root=Path.cwd()
rs=list(csv.DictReader(open('PER_SEED.csv')))
sr=list(csv.DictReader(open('SUMMARY.csv')))
res=[]
for g in ('C','E','D','F'):
 seeds=sorted({r['seed'] for r in rs if r['method']==g})
 ov=[]
 for seed in seeds:
  r=[i for i in rs if (i['obj'],i['method'],i['seed'])==('ALL',g,seed)]
  al=next(i for i in r if i['fold']=='ALL')
  ff=[i for i in r if i['fold']!='ALL']
  w=[int(next(j['mixed'] for j in sr if (j['fold'],j['obj'],j['method'])==(r0['fold'],'ALL',g))) for r0 in ff]
  assert len(w)==3 and sum(w)==188
  rates=[float(a['rank']) for a in ff]
  wp=sum(x*y for x,y in zip(w,rates))/sum(w)
  assert abs(wp-float(al['rank']))<1e-10
  ov.append((mean(rates),wp,float(al['top1_lift']),float(al['top1_place'])))
 names=('rank_macro','rank_weighted','top1_lift','top1_place')
 out={'method':g,'seeds':len(seeds)}
 for k,v in zip(names,zip(*ov)):
  out[k+'_mean']=mean(v)
  out[k+'_sd']=stdev(v) if len(v)>1 else None
 res.append(out)
with open('MACRO_WEIGHTED.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(res[0]));w.writeheader();w.writerows(res)
for row in res:print(row)
allr=[]
for i in range(1,4):
 allr.extend([r['scene_id'] for r in csv.DictReader(open(f'FOLD_{i}/per_scene.csv')) if (r['method'],r['seed'])==('C','fixed') and r['rank']!=''])
print('UNIQUE_MIXED_SCENES',len(set(allr)))

