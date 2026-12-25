from pathlib import Path
import collections,csv,importlib.util,json
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
D=Path(__file__).resolve().parent
p=D.parent/'TASK_39_CONTACT_VISIBILITY/run.py'
sp=importlib.util.spec_from_file_location('vis39',p);w=importlib.util.module_from_spec(sp);sp.loader.exec_module(w)
b=w.b
cam=np.array([.49,-.61,1.16]); aim=np.array([.32,-.27,.93])
Z=(cam-aim)/np.linalg.norm(cam-aim);X=np.cross([0,0,1],Z);X/=np.linalg.norm(X);Y=np.cross(Z,X)
def load(p):return json.loads(p.read_text())
def render(k,i,truth):
 if k not in models:
  tree=b.build_xml(k)
  b.ET.SubElement(tree.getroot().find('worldbody'),'camera',name='fixed_side',pos=b.vec(cam),xyaxes=b.vec(np.r_[X,Y]),fovy='65')
  models[k]=b.mj.MjModel.from_xml_string(b.ET.tostring(tree.getroot(),encoding='unicode'))
 m=models[k];d=b.ex.reset(m,np.asarray(truth));d.qpos[:7]=b.ex.via(np.zeros(7))[-2];b.mj.mj_forward(m,d)
 h,ww=384,512
 with b.mj.Renderer(m,height=h,width=ww) as ren:
  ren.enable_depth_rendering();ren.update_scene(d,camera='fixed_side');dep=ren.render().copy()
 cid=m.camera('fixed_side').id
 R=d.cam_xmat[cid].reshape(3,3);t=d.cam_xpos[cid].copy();f=(h/2)/np.tan(np.deg2rad(m.cam_fovy[cid]/2));v,u=np.indices(dep.shape)
 q=np.stack(((u-(ww-1)/2)*dep/f,((h-1)/2-v)*dep/f,-dep),axis=-1)@R.T+t
 z=q[:,:,2]-b.ex.table_z
 keep=(q[:,:,0]>.21)&(q[:,:,0]<.45)&(q[:,:,1]>-.38)&(q[:,:,1]<-.18)&(z>.008)&(z<b.ex.meta[k]['dims'][2]+.020)
 labels,_=ndimage.label(keep,np.ones((3,3),int));hist=np.bincount(labels.ravel());hist[0]=0
 if hist.max(initial=0)<120:return dep,R,t,f,cKDTree(np.empty((0,3)))
 sel=labels==np.argmax(hist)
 np.savez_compressed(D/f'{k}_{i}_side.npz',depth_m=dep,foreground=sel,R=R,t=t,focal=f)
 return dep,R,t,f,cKDTree(q[sel])
if __name__=='__main__':
 models={}; side={};data={}
 m=load(D.parent/'TASK_36_RANKING_LABEL_EXPANSION/PROTOCOL.json')['object_cases']
 q=load(D.parent/'TASK_38_SHAPE_TRANSFER/PROTOCOL.json')['cases']
 for k,(_,cases) in m.items():
  for s in cases:data[k,s['id']]=s['pose']
 for s in q:data['010',s['id']]=s['pose']
 proto=dict(cam=cam.tolist(),aim=aim.tolist(),rule='per-finger union of head and fixed side observed flags, same 8 mm thresholds; known pose inside simulation renderer only')
 (D/'PROTOCOL.json').write_text(json.dumps(proto,indent=2))
 original=w.sensor; results=[]
 for folder,fn in [('TASK_36_RANKING_LABEL_EXPANSION','NEW_LABELS.csv'),('TASK_38_SHAPE_TRANSFER','SHORT_CAN.csv')]:
  for r in csv.DictReader(open(D.parent/folder/fn)):
   if r['plan']!='1':continue
   k=r['object_id'];i=int(r['scene'])
   if (k,i) not in side:side[k,i]=render(k,i,data[k,i])
   head=w.row(r)
   w.sensor=lambda k,i:side[k,i]
   try:x=w.row(r)
   finally:w.sensor=original
   out=dict(k=k,scene=i,family=r['family'],lift=int(r['qualified_lift']),place=int(r['place']),head=head['two_sides_observed'],side=x['two_sides_observed'])
   fingers={n:int(head[n+'_observed'] or x[n+'_observed']) for n in b.DIGITS}
   out['both']=int(fingers['thumb'] and any(fingers[n] for n in b.DIGITS[1:]))
   out['merged_score']=-(min(head['thumb_near_mm'],x['thumb_near_mm'])+min(min(head[n+'_near_mm'],x[n+'_near_mm']) for n in b.DIGITS[1:]))
   out['head_score']=head['direct_distance_score']
   results.append(out)
 b.write(D/'PAIRED.csv',results)
 for k in ('002','021','004','010','all'):
  rr=[r for r in results if k=='all' or k==r['k']]
  pos=[r for r in rr if r['lift']];neg=[r for r in rr if not r['lift']]
  g=collections.defaultdict(list)
  for r in rr:g[r['k'],r['scene']].append(r)
  print(k,'candidates',len(rr),'positive',len(pos),'head_to_two_true',sum(r['head'] for r in pos),sum(r['both'] for r in pos),'negative',len(neg),'head_to_two_false',sum(r['head'] for r in neg),sum(r['both'] for r in neg),'top1',[sum(max(q,key=lambda r:r[n])['lift'] for q in g.values()) for n in ('head_score','merged_score')], 'scenes',len(g),flush=True)
 assert len(results)==122
