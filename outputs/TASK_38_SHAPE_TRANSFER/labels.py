from pathlib import Path
D=Path(__file__).resolve().parent
P=D.parent/'TASK_36_RANKING_LABEL_EXPANSION/run.py'
exec(compile(P.read_text().rsplit("if __name__==",1)[0],str(P),'exec'))
if __name__=='__main__':
 cache=w.p.init();b=w.p.b;ns['b']=b;w.b=b;original=b.build_xml;ns['D']=D
 arm=inspect.getsource(b.arm_plan);alt=dict(cache,capture={})
 exec(arm.replace('dest,dest-v','dest,dest-v_retreat').replace('(m,est,c,target,R,v):','(m,est,c,target,R,v,v_retreat):').replace('    V=np.gradient(Q,DT,axis=0)','    capture["Q"]=Q.copy()\n    V=np.gradient(Q,DT,axis=0)'),alt)
 k='010';ns['k']=k;w.base=b.ex.model(k)
 r=next(z for z in csv.DictReader(open(D.parent/'TASK_11A_REVO_BENCH/REPEAT.csv')) if (z['object_id'],z['scene'],z['mode'])==(k,'0','G1'))
 ref=json.loads(r['reference']);base=json.loads(r['nominal_pose']);members=diversify(ref)
 rng=np.random.default_rng(381219)
 cases=[]
 for i,(x,y,yaw) in enumerate(((.305,-.278,-8),(.321,-.269,8),(.339,-.288,16),(.348,-.299,26))):
  dx,dy=rng.uniform(-.003,.003,2)
  cases.append(dict(id=i,band='normal' if i<2 else 'hard',pose=[x+dx,y+dy,base[2],*b.ex.quat(b.ex.rot(yaw)@b.ex.mat(base[3:]))]))
 mesh=trimesh.load_mesh(D.parents[1]/'work/t5/assets/010.obj',process=False)
 mesh_tree=cKDTree(trimesh.sample.sample_surface(mesh,24000,seed=3636)[0])
 (D/'PROTOCOL.json').write_text(json.dumps(dict(cases=cases,object_id=k,training='original 8 scenes vs same plus all 4 box scenes; frozen network',test='short can entirely out of training, new pose list frozen before rendering',families=CAND),indent=2))
 jobs=[]
 for s in cases:
  truth=np.array(s['pose'])
  try:p=register_box(depth_points(truth,f'{k}_{s["id"]}')).tolist()
  except ValueError:p=None
  print('depth',s['id'],None if p is None else float(np.linalg.norm(np.array(p[:3])-truth[:3])*1000),flush=True)
  jobs.extend((s,p,m,'new_heldout_object') for m in members)
 with Pool(6) as pool: rows=pool.map(worker,jobs)
 b.write(D/'SHORT_CAN.csv',[dict({'pitch':'','distance_m':''},**r) if 'pitch' not in r else r for r in rows])
 print('short_can',len(rows),{x:sum(int(r[x] or 0) for r in rows) for x in ('plan','qualified_lift','place')},flush=True)
