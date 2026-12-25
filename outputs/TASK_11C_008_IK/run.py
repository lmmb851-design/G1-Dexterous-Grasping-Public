import csv,inspect,json,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'TASK_11A_REVO_BENCH'
# Use a distinct module name even if the previous experiment has the same filename.
import importlib.util
spec=importlib.util.spec_from_file_location('t11a',BASE/'run.py')
b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
np,mj,ex=b.np,b.mj,b.ex
old_ik=ex.ik
last={}
def capture(*a):
    global last
    last={}
    result=old_ik(*a)
    if result[0] is not None:last['knots']=result[0]
    return result
# Preserve the historical planner. Add only first-collision recording.
env=dict(b.__dict__,last_contact={})
source=inspect.getsource(b.arm_plan)
key="return None,'collision:'"
assert source.count(key)==1
source=source.replace(key,"last_contact.update(collision_at_s=float(t[n]), collision_dist_mm=float(1000*con.dist), collision_geoms='+'.join(m.geom(int(g)).name for g in con.geom)); "+key)
exec(compile(source,'arm_plan_instrumented','exec'),env)
plan=env['arm_plan']
seed0=np.array([-.5,-.4,0,0,0,.1,0])
source=inspect.getsource(old_ik)
assert source.count('q[:] = [-0.5, -0.4, 0, 0, 0, 0.1, 0]')==1
namespace=dict(old_ik.__globals__,initial=seed0)
exec(compile(source.replace('q[:] = [-0.5, -0.4, 0, 0, 0, 0.1, 0]','q[:] = initial'),'ik_initial_only','exec'),namespace)
seed_ik=namespace['ik']
def run_seed(m,est,ref,target,R,v,seed):
    if seed is None:ex.ik=capture
    else:
        namespace['initial']=seed
        def ik(*a):
            global last
            last={}
            result=seed_ik(*a)
            if result[0] is not None:last['knots']=result[0]
            return result
        ex.ik=ik
    env['last_contact'].clear()
    st=time.perf_counter()
    try: cmd,why,ok=plan(m,est,ref,target,R,v)
    finally: ex.ik=old_ik
    q=last.get('knots')
    margin=travel=''
    if q is not None:
        margin=float(np.min(np.minimum(q-m.jnt_range[:7,0],m.jnt_range[:7,1]-q)))
        travel=float(np.sum(abs(np.diff(q,axis=0))))
    return cmd,dict(reason=why or 'pass',ik_success=int(ok),planning_pass=int(cmd is not None),solve_ms=1000*(time.perf_counter()-st),margin_rad=margin,travel_rad=travel,**env['last_contact'])
def evaluate_saved(m,k,ref,truth,est):
    return b.simulate(k,ref,truth,est,'G1')[0]
def main():
    with (BASE/'REPEAT.csv').open() as f:
        rr=[r for r in csv.DictReader(f) if r['object_id']=='008']
    paired={(int(r['scene']),r['mode']):r for r in rr}
    assert len(paired)==20
    m=ex.model('008');ex.apply(m,'F1','P0')
    lo,hi=m.jnt_range[:7].T
    rng=np.random.default_rng(11008)
    raw=[np.zeros(7),b.ex.via(np.zeros(7))[-2],(lo+hi)/2,*[seed0+rng.normal(0,s,7) for s in [.25,.4,.55,.7,.9,1.1]]]
    seeds=[np.clip(s,lo+.001,hi-.001) for s in raw]
    assert len(seeds)==9
    audit=[];trials=[]
    for j in range(10):
        a,g=[paired[j,h] for h in ('bench','G1')]
        for field in ('reference','seed','true_pose','nominal_pose'):
            assert json.loads(a[field])==json.loads(g[field])
        est,truth=[np.array(json.loads(g[f])) for f in ('nominal_pose','true_pose')]
        c=json.loads(g['reference']);target,R,v=b.pose_world(est,c)
        cmd,r=run_seed(m,est,c,target,R,v,None)
        assert r['reason']==g['reason'] and int(g['Y2'])==0 and int(a['Y2'])==1
        audit.append(dict(scene=j,init=0,**r))
        passed=[]
        for i,s in enumerate(seeds,1):
            cmd,r=run_seed(m,est,c,target,R,v,s)
            audit.append(dict(scene=j,init=i,seed_rad=json.dumps(s.tolist()),**r))
            if r['planning_pass']:passed.append((r['margin_rad'],-r['travel_rad'],i))
        if passed:
            i=max(passed)[2];orig=b.arm_plan
            b.arm_plan=lambda m,est,ref,target,R,v: extract(m,est,ref,target,R,v,seeds[i-1])
            try:result=evaluate_saved(m,'008',c,truth,est)
            finally:b.arm_plan=orig
            trials.append(dict(scene=j,selected_init=i,**result))
        print('scene',j,'baseline',g['reason'],'feasible',len(passed),flush=True)
    b.write(HERE/'IK_AUDIT.csv',audit)
    if trials:b.write(HERE/'G1_REPLAY.csv',trials)
    print('COMPLETE',len(audit),'PHYSICS_REPLAYS',len(trials),flush=True)
def extract(m,est,c,target,R,v,seed):
    cmd,diag=run_seed(m,est,c,target,R,v,seed)
    return cmd,('' if diag['planning_pass'] else diag['reason']),bool(diag['ik_success'])
if __name__=='__main__':main()
