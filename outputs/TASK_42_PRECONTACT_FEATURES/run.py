from pathlib import Path
import importlib.util, csv, json
D=Path(__file__).resolve().parent
score=D.parent/'TASK_37_SCORING_PILOT/run.py'
code=score.read_text().rsplit("if __name__==",1)[0].replace("(L if k=='004' else V)","(D.parent/'TASK_38_SHAPE_TRANSFER' if k=='010' else L if k=='004' else V)")
exec(compile(code,str(score),'exec'))
from scipy.spatial import cKDTree
p39=D.parent/'TASK_39_CONTACT_VISIBILITY/run.py'
spec=importlib.util.spec_from_file_location('pads',p39);w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
b=w.b
area_names=['thumb_proximal',*[n+'_touch' for n in ('index','middle','ring','pinky')]]
caches={}
def prep(k,i):
 if (k,i) not in caches:
  P=points(k,i); dep,R,t,f,_=w.sensor(k,i);pc=cKDTree(P)
  distances,idx=pc.query(P,k=12)
  neighbors=P[idx]
  a=neighbors-neighbors.mean(axis=1,keepdims=True)
  n=np.linalg.eigh(np.einsum('npi,npj->nij',a,a))[1][:,:,0]
  n*=np.where(np.sum(n*(t-P),axis=1)>0,1,-1)[:,None]
  caches[k,i]=pc,n,dep,R,t,f
 return caches[k,i]
def local(row):
 k=row['object_id'];i=int(row['scene']);pc,n,dep,R,t,f=prep(k,i);h,ww=dep.shape
 m,jids,_,_=w.get(k)
 ids=[m.geom(f'revo_right_{s}_link_col').id for s in area_names]
 q=np.array(json.loads(row['estimate']));c=json.loads(row['pose']);p,T,_=b.pose_world(q,c)
 d=b.mj.MjData(m);pre=np.array(c['hand_pregrasp_6d']);close=np.array(c['hand_close_6d'])
 series=[]
 for frac in (.5,.75,1.):
  d.qpos[jids]=pre+(close-pre)*frac
  for a in range(m.neq):
   j,l=m.eq_obj1id[a],m.eq_obj2id[a];d.qpos[m.jnt_qposadr[j]]=np.polynomial.polynomial.polyval(d.qpos[m.jnt_qposadr[l]],m.eq_data[a,:5])
  b.mj.mj_kinematics(m,d)
  near=[];visibility=[];norm=[];dist=[]
  for g in ids:
   mid=m.geom_dataid[g];j=m.mesh_vertadr[mid];cnt=m.mesh_vertnum[mid]
   q0=m.mesh_vert[j:j+cnt];q0=q0[::max(1,cnt//150)]
   Q=(q0@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g])@T.T+p
   dd,ix=pc.query(Q);order=np.argsort(dd)[:max(3,len(dd)//10)]
   v=(Q-t)@R
   z=v[:,2]*-1
   u=np.rint(f*v[:,0]/np.maximum(z,.01)+(ww-1)/2).astype(int);y=np.rint((h-1)/2-f*v[:,1]/np.maximum(z,.01)).astype(int)
   ok=(z>.01)&(u>=0)&(u<ww)&(y>=0)&(y<h)
   vis=np.zeros(len(dd),bool);vis[ok]=z[ok]<=dep[y[ok],u[ok]]+.008
   dv=dd[order];nn=n[ix[order]];dist.append(np.median(dv));near.append(np.mean((dd<.008)&vis));visibility.append(np.mean(vis));norm.append(np.mean(nn,axis=0))
  norm=np.array(norm);dist=np.array(dist)
  # Observed normals are camera-facing estimates, not contact forces.
  series.append(np.r_[dist*10,near,visibility,norm[:,2],norm[1:]@norm[0]])
 return np.concatenate(series)
if __name__=='__main__':
 old=list(csv.DictReader((L/'NEW_LABELS.csv').open()))
 test=list(csv.DictReader((D.parent/'TASK_38_SHAPE_TRANSFER/SHORT_CAN.csv').open()))
 rows=[r for r in old+test if r['plan']=='1']
 assert len(rows)==122
 x,p,g=map(np.array,zip(*map(feat,rows)));u=np.array([local(r) for r in rows])
 y=np.array([int(r['qualified_lift']) for r in rows]);z=np.array([int(r['place']) for r in rows])
 mask=np.array([r['split'] in ('training_pool','heldout_object') for r in rows])
 grp=collections.defaultdict(list)
 for i,r in enumerate(rows):
  if not mask[i]:grp[(r['split'],r['object_id'],int(r['scene']))].append(i)
 np.savez_compressed(D/'FEATURES.npz',baseline=x,local=u,train=mask,object_id=[r['object_id'] for r in rows],scene=[r['scene'] for r in rows],family=[r['family'] for r in rows])
 out=[]
 for variant,X in [('global',x),('global_local',np.c_[x,u])]:
  X=StandardScaler().fit(X[mask]).transform(X)
  lr=LogisticRegression(C=1.,max_iter=250,random_state=371219).fit(X[mask],y[mask])
  f,pp,yy=[torch.as_tensor(t,dtype=torch.float32) for t in (X,p,y)]
  model={'LR':lr.decision_function(X)}
  for mode,zero in (('PointNet',False),('no_raw_cloud',True)):
   rr=[fit(f,pp,yy,mask,seed,zero) for seed in (37,137,237)]
   model[mode]=np.mean([a for _,a in rr],axis=0)
  for mode,sc in model.items():
   for (split,k,i),ix in grp.items():
    ii=np.array(ix); j=ii[np.argmax(sc[ii])]
    out.append(dict(variant=variant,model=mode,split=split,object_id=k,scene=i,lift=int(y[j]),place=int(z[j]),pairs=pair(y[ii],sc[ii]),choice=rows[j]['family']))
 for split in ('heldout_pose','new_heldout_object'):
  for variant in ('global','global_local'):
   for mode in ('LR','PointNet','no_raw_cloud'):
    r=[x for x in out if (x['split'],x['variant'],x['model'])==(split,variant,mode)]
    p0=[x['pairs'] for x in r if x['pairs'] is not None]
    print(split,variant,mode,len(r),sum(x['lift'] for x in r),sum(x['place'] for x in r),np.mean(p0) if p0 else None,[x['choice'] for x in r],flush=True)
 with (D/'PAIRED.csv').open('w',newline='') as o:
  a=csv.DictWriter(o,fieldnames=list(out[0]));a.writeheader();a.writerows(out)
 (D/'PROTOCOL.json').write_text(json.dumps(dict(areas=area_names,closing_fractions=[.5,.75,1.],sensor='only pregrasp head depth and estimated pose',short_can='previously examined diagnostic, not novel-object confirmation',force_usage='none'),indent=2))
