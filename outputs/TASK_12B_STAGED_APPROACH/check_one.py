import json
import test_paths as a
np=a.np
g=a.p.hist[a.k,0]; est=np.array(json.loads(g['nominal_pose']));truth=np.array(json.loads(g['true_pose']))
a.b.rig_model(a.k)
m=a.ex.model(a.k);a.ex.apply(m,'F1','P0'); rng=np.random.default_rng(1238);home=a.ex.via(np.zeros(7))[-2]
q0=np.array([-.5,-.4,0,0,0,.1,0])
res=[]
cand='z5_t0_y90'
for name in ('base',cand):
 c=a.cs[name]; r,_=a.b.simulate(a.k,c,truth,est,'bench')
 res.append(dict(label=name,**r))
a.b.write(a.D/'BENCH_0.csv',res)
T,R,v=a.b.pose_world(est,a.cs[cand]);pre=T-v/np.linalg.norm(v)*.020;d=a.ex.reset(m,est)
h=a.cs[cand]['hand_pregrasp_6d']
out=[]
for i,s in enumerate([home,q0,*[q0+rng.normal(0,.6,7) for _ in range(4)]]):
 q=a.solve(m,d,s,T,R)
 if q is None:continue
 e,dist=a.check(m,d,[q],h,True)
 if e:continue
 for label,end,n in [('insertion',pre,8),('lift',T+np.array([0,0,.05]),10)]:
  Q=a.line(m,d,q,T,end,R,n)
  why,gap=a.check(m,d,a.polys(Q),h,True) if Q is not None else ('IK',float('nan'))
  out.append(dict(seed=i,stage=label,reason=why or 'pass',min_gap_mm=1000*gap,endpoint_mm=1000*dist))
a.b.write(a.D/'LOCAL_PHASE_0.csv',out)
print([(r['label'],r['Y2'],r['full_hold2'],r['reason']) for r in res]);print(out)
