from pathlib import Path
import csv,json
D=Path(__file__).resolve().parent
original=(D.parent/'TASK_46_FORMAL_FRUIT/score.py').read_text()
prefix=original[:original.index('x,p,g=map')]
prefix=prefix.replace("ids=('013','017')","ids=('005','006','008','009','013','017')")
prefix=prefix.replace("test=[r for k in ids for r in csv.DictReader((D/f'{k}_LABELS.csv').open())]","""table={'005':'TASK_44_BLIND_SOUP_CAN/SOUP_CAN.csv','006':'TASK_47_IRREGULAR_MUSTARD/006_LABELS.csv','008':'TASK_43_BLIND_THIN_BOX/THIN_BOX.csv','009':'TASK_48_HELDOUT_GELATIN_BOX/009_LABELS.csv','013':'TASK_46_FORMAL_FRUIT/013_LABELS.csv','017':'TASK_46_FORMAL_FRUIT/017_LABELS.csv'}
test=[r for file in table.values() for r in csv.DictReader((D.parent/file).open())]
assert all(r['object_id']==key for key,f in table.items() for r in csv.DictReader((D.parent/f).open()))
""")
prefix=prefix.replace("for k in ids:b.ex.meta[k]=meta[k]","for k in ids:\n if k in meta:b.ex.meta[k]=meta[k]")
prefix=prefix.replace("return src[src.index", "src=src.replace('if k == \"002\":','if k in (\"002\",\"005\"):')\n return src[src.index")
prefix=prefix.replace("orig=b.build_xml","env=dict(b.build_xml.__globals__)\nexec(get_source().replace('(\"004\",\"008\")','(\"004\",\"008\",\"009\")'),env)\norig=env['build_xml']")
prefix=prefix.replace("with np.load(D/f'{k}_{i}_rgbd.npz')","with np.load((D.parent/table[k]).parent/f'{k}_{i}_rgbd.npz')")
exec(compile(prefix,"frozen_scorer_adapter","exec"))
rows=[r for r in old if r['plan']=='1' and r['split'] in ('training_pool','heldout_object')]+[r for r in test if r['plan']=='1']
assert len(set((r['object_id'],r['scene'],r['family']) for r in rows))==len(rows)
x,p,g=map(np.array,zip(*map(feat,rows)));u=np.array([local(r) for r in rows])
train=np.array([r['object_id'] not in ids for r in rows])
assert train.sum()==74 and len({(r['object_id'],r['scene']) for r in test})==56
z=dict(x=x,cloud_m=p/10,local=u,geom=g,train=train,y=np.array([int(r['qualified_lift']) for r in rows]),place=np.array([int(r['place']) for r in rows]),obj=[r['object_id'] for r in rows],scene=[int(r['scene']) for r in rows],family=[r['family'] for r in rows],test_scenes=sorted({f"{r['object_id']}:{r['scene']}" for r in test}))
assert all(np.isfinite(z[t]).all() for t in ('x','cloud_m','local','geom'))
np.savez_compressed(D/'FROZEN_INPUT.npz',**z)
print('train',sum(train),'test_planned',sum(~train),'test_scenes',len(z['test_scenes']))
