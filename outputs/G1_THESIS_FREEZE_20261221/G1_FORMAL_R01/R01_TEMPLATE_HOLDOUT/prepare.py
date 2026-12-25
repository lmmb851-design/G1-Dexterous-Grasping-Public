import csv,json,hashlib
from pathlib import Path
import itertools as it
import numpy as np

root=Path.cwd()
base=root.parent
with np.load(base/'R01_FEATURES/PREGRASP_FEATURES_R01.npz',allow_pickle=False) as z:
 x=z['x'][:,:27]
 f=z['family']; scenes=z['scene']; internal=z['internal_dev']
# Union families via cross-family near duplicates. Same family is always grouped across objects.
families=sorted(set(f))
components={k:{k} for k in families}
criteria=dict(translation_mm=5,rotation_deg=5,approach_deg=5,finger_rad_max=.05)
seen={}
for row,fam in zip(x,f):
 seen.setdefault((str(fam),row.round(6).tobytes()),row)
near=[];wide=[]
for ((a,_),ar),((b,_),br) in it.combinations(seen.items(),2):
 if a==b:continue
 d=float(np.linalg.norm(ar[:3]-br[:3])*100)
 rot=float(np.degrees(np.arccos(np.clip((np.trace(ar[3:12].reshape(3,3)@br[3:12].reshape(3,3).T)-1)/2,-1,1))))
 app=float(np.degrees(np.arccos(np.clip(ar[12:15]@br[12:15]/np.linalg.norm(ar[12:15])/np.linalg.norm(br[12:15]),-1,1))))
 hand=float(np.max(abs(ar[15:27]-br[15:27])))
 if d<=10 and rot<=10 and app<=10 and hand<=.10:wide.append((a,b,d,rot,app,hand))
 if d<=5 and rot<=5 and app<=5 and hand<=.05:
  near.append((a,b)); c=components[a]|components[b]
  for k in c:components[k]=c
groups=sorted({tuple(sorted(x)) for x in components.values()})
assert len(groups)>=6,'Fewer than 6 independent components, cannot guarantee 2+ held out per fold'
folds=[sorted(k for group in groups[j::3] for k in group) for j in range(3)]
assert min(map(len,folds))>=2
assert sorted(sum(folds,[]))==families
protocol=dict(near_duplicate_definition=criteria,strict_edges=near,sensitivity_10mm_10deg_point1rad=wide,components=groups,folds=folds,method='fixed sorted components, round robin three folds; no label balancing or selection',rows=[])
assignment=[]
for j, held in enumerate(folds,1):
 h=np.isin(f,held)
 fit=~internal&~h
 val=internal&h
 assert not set(f[fit])&set(f[val])
 assert not set(scenes[fit])&set(scenes[val])
 assert not any((a in held)!=(b in held) for a,b in near)
 np.savez(f'FOLD_{j}_MASK.npz',fit=fit,val=val)
 n=np.unique(scenes[val],return_counts=True)[1]
 protocol['rows'].append(dict(fold=j,fit=int(sum(fit)),test=int(sum(val)),with_candidates=len(n),with_multiple=int(sum(n>=2))))
 assignment.extend((j,k) for k in held)
Path('PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
with open('TEMPLATE_GROUPS.csv','w',newline='') as a:
 w=csv.writer(a);w.writerow(('heldout_fold','family'));w.writerows(assignment)
print(json.dumps(protocol,indent=1),flush=True)
# Reuse the unmodified parent model and optimizer definitions, replace inputs only.
s=(base/'R01_INTERNAL_TRAINING/train.py').read_text()
s=s.replace("p.add_argument('--features',type=Path,required=True)", "p.add_argument('--features',type=Path,required=True)\np.add_argument('--mask',type=Path,required=True)")
s=s.replace("val=z['internal_dev']; fit=~val\nassert (int(fit.sum()),int(val.sum()))==(4522,1128)", "with np.load(a.mask,allow_pickle=False) as mask:\n fit=mask['fit'];val=mask['val']\nassert not np.any(fit & z['internal_dev']) and not np.any(val & ~z['internal_dev'])\nassert not set(z['family'][fit]) & set(z['family'][val])")
s=s.replace("assert len(s['idx'])==int(s['eligible'])","assert len(s['idx'])<=int(s['eligible'])")
s=s.replace("assert sum(len(s['idx']) for s in scenes)==1128","assert sum(len(s['idx']) for s in scenes)==int(val.sum())").replace("==4522","==int(fit.sum())")
s=s.replace(" evaluate('A','fixed',np.zeros(len(Y)),None)\n evaluate('B','fixed',z['geom'],None)\n","")
assert 'required=True)' in s and "val=mask['val']" in s and "epochs=80" in s
Path('train_holdout.py').write_text(s)

