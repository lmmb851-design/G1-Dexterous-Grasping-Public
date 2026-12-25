from pathlib import Path
import csv,inspect,ctypes as ct
D=Path(__file__).resolve().parent
S=D.parent/'TASK_32_RGBD_POSE_PAIR/run.py'
exec(compile(S.read_text().rsplit("if __name__==",1)[0],str(S),'exec'))
lib=ct.CDLL(str(D/'monitor.so'))
set_area=lib.area_target
set_area.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int];set_area.restype=None
def instrument(m,d,ctrl,cls,oq,ov):
 n=len(ctrl);s=np.zeros((n,25));ss=np.zeros((n,20));pad=np.zeros((n,5,4));snap=np.zeros(m.nq+m.nv);qlog=[]
 geoms=[g for g in range(m.ngeom) if m.geom(g).name.startswith('revo_right_') and m.geom(g).name.endswith('_col')]
 names=[m.geom(g).name.removeprefix('revo_right_').removesuffix('_link_col') for g in geoms]
 zones=np.full(m.ngeom,-1,np.int32);zones[geoms]=np.arange(len(geoms))
 aa=np.zeros((n,len(geoms),4))
 for i in range(0,n,8):
  j=min(n,i+8);set_area(zones.ctypes.data,aa[i:j].ctypes.data,len(geoms))
  err=fn(m._address,d._address,j-i,cls.ctypes.data,m.body('right_base_link').id,m.body('target').id,oq,ov,ctrl[i:j].ctypes.data,s[i:j].ctypes.data,ss[i:j].ctypes.data,pad[i:j].ctypes.data,-1,snap.ctypes.data)
  if err:raise RuntimeError(err)
  qlog.append((d.time,float(np.rad2deg(d.qpos[ns['waist']]))))
 set_area(None,None,0)
 if n==b.N:
  assert np.max(abs(aa[:,:,1].sum(1)-ss[:,9]))<1e-7
  np.savez_compressed(D/(tag+'_areas.npz'),areas=aa,names=names,states=s,signals=ss)
 return s,ss,pad,qlog
if __name__=='__main__':
 cache=w.p.init();b=w.p.b;ns['b']=b;w.b=b;original=b.build_xml;ns['D']=D
 fn=lib.collect;fn.argtypes=b.native.argtypes;fn.restype=b.native.restype
 ns['collect']=instrument
 arm=inspect.getsource(b.arm_plan);alt=dict(cache,capture={})
 exec(arm.replace('dest,dest-v','dest,dest-v_retreat').replace('(m,est,c,target,R,v):','(m,est,c,target,R,v,v_retreat):').replace('    V=np.gradient(Q,DT,axis=0)','    capture["Q"]=Q.copy()\n    V=np.gradient(Q,DT,axis=0)'),alt)
 z=D.parent/'TASK_38_SHAPE_TRANSFER'; q=D.parent/'TASK_36_RANKING_LABEL_EXPANSION'
 protocols={'010':{x['id']:x['pose'] for x in json.loads((z/'PROTOCOL.json').read_text())['cases']},'002':{x['id']:x['pose'] for x in json.loads((q/'PROTOCOL.json').read_text())['object_cases']['002'][1]}}
 jobs={'010':[r for r in csv.DictReader(open(z/'SHORT_CAN.csv')) if r['family'] in ('original','high')], '002':[r for r in csv.DictReader(open(q/'NEW_LABELS.csv')) if r['object_id']=='002' and int(r['scene']) in (2,22) and r['family'] in ('original','high')]}
 rows=[]
 for k,rr in jobs.items():
  ns['k']=k;w.base=b.ex.model(k)
  wt=b.ex.meta[k]['mass']*9.81
  for r in rr:
   i=int(r['scene']);tag=f'{k}_{i}_{r["family"]}'
   c=json.loads(r['pose']);ns['c']=c;truth=np.asarray(protocols[k][i]);e=np.asarray(json.loads(r['estimate']))
   x=policy(truth,e,tag,'replay');assert (x['plan'],x['lift'],x['place'])==tuple(int(r[a]) for a in ('plan','lift','place')),(r,x)
   with np.load(D/(tag+'_areas.npz')) as f:
    for phase,sl in [('closing',b.win(6,6.3)),('rise',b.win(6.3,7.3)),('hold',b.win(7.3,8.4))]:
     A=f['areas'][sl]
     for j,name in enumerate(f['names']):
      F=A[:,j,0];V=A[:,j,1];C=A[:,j,3]>0
      rows.append(dict(object_id=k,scene=i,family=r['family'],phase=phase,region=str(name),contact_s=float(C.sum()*b.DT),normal_N=float(F[C].mean()) if C.any() else 0,mean_vertical_N=float(V.mean()),weight_pct=100*float(V.mean())/wt,slip_mm_s=1000*float(A[:,j,2].sum()/max(F.sum(),1e-12))))
 b.write(D/'SEGMENTS.csv',rows)
 for k in jobs:
  for family in ('original','high'):
   rr=[r for r in rows if (r['object_id'],r['family'],r['phase'])==(k,family,'hold')]
   sums={n:np.mean([r['mean_vertical_N'] for r in rr if r['region']==n]) for n in dict.fromkeys(r['region'] for r in rr)}
   print(k,family,'vertical_N',round(sum(sums.values()),3),sorted(sums.items(),key=lambda x:-x[1])[:8],flush=True)
