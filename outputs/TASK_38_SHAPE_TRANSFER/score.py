from pathlib import Path
D=Path(__file__).resolve().parent
S=D.parent/'TASK_37_SCORING_PILOT/run.py'
src=S.read_text().rsplit("if __name__==",1)[0].replace("(L if k=='004' else V)","(D if k=='010' else L if k=='004' else V)")
exec(compile(src,str(S),'exec'))
old=list(csv.DictReader((L/'NEW_LABELS.csv').open()))
test=list(csv.DictReader((D/'SHORT_CAN.csv').open()))
allrows=[r for r in old+test if r['plan']=='1']
x,p,g=map(np.array,zip(*map(feat,allrows)))
y=np.array([int(r['qualified_lift']) for r in allrows]);z=np.array([int(r['place']) for r in allrows])
groups={i:np.array([j for j,r in enumerate(allrows) if r['object_id']=='010' and int(r['scene'])==i],dtype=int) for i in range(4)}
res=[]
for label,extra in (('original',False),('with_box',True)):
 mask=np.array([r['split']=='training_pool' or (extra and r['split']=='heldout_object') for r in allrows])
 assert not any(allrows[i]['object_id']=='010' for i in np.flatnonzero(mask))
 f=StandardScaler().fit(x[mask]).transform(x)
 lr=LogisticRegression(C=1.,max_iter=250,random_state=371219).fit(f[mask],y[mask])
 ft,pt,yt=[torch.as_tensor(a,dtype=torch.float32) for a in (f,p,y)]
 methods={'random':np.zeros(len(y)),'geometry':g,'logistic':lr.decision_function(f),'oracle':np.ones(len(y))}
 for mode,zero in (('pointnet',False),('pointnet_no_cloud',True)):
  runs=[fit(ft,pt,yt,mask,s,zero) for s in (37,137,237)]
  methods[mode]=np.mean([q for _,q in runs],axis=0)
  for j,(m,q) in enumerate(runs):torch.save(m.state_dict(),D/f'{label}_{mode}_{j}.pt')
 for mode,scores in methods.items():
  n=[0.,0.];a=[]
  for scene,ix in groups.items():
   if len(ix)==0:
    res.append(dict(training=label,method=mode,scene=scene,eligible=0,lift=0,place=0,pair='',choice=''))
    continue
   a0=pair(y[ix],scores[ix]) if mode!='oracle' else None
   if a0 is not None:a.append(a0)
   if mode=='random':s,t=y[ix].mean(),z[ix].mean();ch=''
   elif mode=='oracle':s,t=y[ix].max(),z[ix].max();ch=''
   else:
    j=ix[scores[ix].argmax()];s,t=y[j],z[j];ch=allrows[j]['family']
   n[0]+=s;n[1]+=t
   res.append(dict(training=label,method=mode,scene=scene,eligible=len(ix),lift=s,place=t,pair=a0,choice=ch))
  print('SCORE',label,int(mask.sum()),mode,'top1',n,'pair',np.mean(a) if a else None,flush=True)
with (D/'TOP1.csv').open('w',newline='') as o:
 w=csv.DictWriter(o,fieldnames=list(res[0]));w.writeheader();w.writerows(res)
