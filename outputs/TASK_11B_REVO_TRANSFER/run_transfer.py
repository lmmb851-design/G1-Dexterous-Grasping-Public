"""TASK11A replay with independently implemented opposition timing (MuJoCo only)."""
import copy,csv,json,os,sys
from pathlib import Path
from multiprocessing import Pool
from functools import lru_cache
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'TASK_11A_REVO_BENCH'
sys.path.insert(0,str(BASE))
import run as b
np=b.np
OBJECTS=('002','010','021')
with (BASE/'REPEAT.csv').open() as f:
    HIST={(r['object_id'],int(r['scene']),r['mode']):r for r in csv.DictReader(f)}
ORIGINAL=b.hand_commands
EVAL=b.evaluate
MOTOR=np.array([.55,1.45,1.4,1.4,0.,0.])
assert (MOTOR<=b.MOTOR_LIMIT).all()
def new_hand(c):
    if not c.get('transfer'):return ORIGINAL(c)
    t=b.TIME
    a=np.zeros((len(t),6))
    a[:,1]=b.sm((t-1.3)/.2)*MOTOR[1]
    progress=np.clip((t-2.6)/2.8,0,1)
    a[:,0]=np.clip(progress/.4,0,1)*MOTOR[0]
    a[:,2:4]=(np.clip((progress-.3)/.7,0,1)*MOTOR[2])[:,None]
    a-=np.minimum(np.maximum(t[:,None]-11.4,0)*np.array(b.ex.hand['preshape']['slew_rate_rad_s']),MOTOR)
    assert np.all(a>=-1e-9) and np.all(a<=b.MOTOR_LIMIT+1e-9)
    return a
b.hand_commands=new_hand
def with_tilt(k,s,f,pads,truth,est,target,R,path):
    out=EVAL(k,s,f,pads,truth,est,target,R,path)
    # Body vertical-axis deflection versus initial orientation, does not count yaw.
    ref=b.ex.mat(truth[3:])[:,2]
    ang=np.rad2deg(np.arccos(np.clip([b.ex.mat(q)[:,2]@ref for q in s[b.win(6.3,9.3),3:7]],-1,1)))
    out['tilt_lift_hold_peak_deg']=float(ang.max())
    return out
b.evaluate=with_tilt

@lru_cache(None)
def pocket(k):
    m=b.rig_model(k);d=b.mj.MjData(m)
    for i,q in enumerate(MOTOR):
        jid=int(m.actuator_trnid[i,0])
        d.qpos[m.jnt_qposadr[jid]]=q
    for e in range(m.neq):
        distal,prox=int(m.eq_obj1id[e]),int(m.eq_obj2id[e])
        assert 'distal' in m.joint(distal).name and 'proximal' in m.joint(prox).name
        assert m.eq_data[e,1]==(1. if 'thumb' in m.joint(distal).name else 1.155)
        d.qpos[m.jnt_qposadr[distal]]=m.eq_data[e,1]*d.qpos[m.jnt_qposadr[prox]]
    b.mj.mj_forward(m,d)
    root=d.body('right_base_link')
    tip=[d.geom('revo_right_'+n+'_touch_link_col').xpos for n in ('thumb','index','middle')]
    return root.xmat.reshape(3,3).T@(np.mean(tip,axis=0)-root.xpos)

def run_one(job):
    k,j,mode,variant=job
    old=HIST[k,j,mode]
    other=HIST[k,j,'bench' if mode=='G1' else 'G1']
    for name in ('nominal_pose','true_pose','reference'):
        assert json.loads(old[name])==json.loads(other[name])
    truth=np.array(json.loads(old['true_pose']))
    est=np.array(json.loads(old['nominal_pose']))
    c=json.loads(old['reference'])
    nominal=np.array(c['palm_relative_pose'][:3])
    if variant!='S0':
        c['transfer']=True
        c['hand_pregrasp_6d']=[0,1.45,0,0,0,0]
        c['hand_close_6d']=MOTOR.tolist()
    if variant=='S2':
        # Keep original orientation/approach to isolate translation. Compute the
        # pocket from this MJCF's pad centers, not the source's wrist offset.
        # Mesh origin was centered; aim the local pocket at that center.
        c['palm_relative_pose'][:3]=(-b.ex.mat(c['palm_relative_pose'][3:])@pocket(k)).tolist()
    info,_=b.simulate(k,c,truth,est,mode)
    return dict(object_id=k,scene=j,mode=mode,variant=variant,seed=old['seed'],
                pose=json.dumps(c['palm_relative_pose']),truth=old['true_pose'],estimate=old['nominal_pose'],
                palm_shift_mm=float(1000*np.linalg.norm(np.array(c['palm_relative_pose'][:3])-nominal)),
                **info)
def credible(r,field):
    return int(r[field]) and not (int(r.get('self_pre') or 0) or int(r.get('deep_pre') or 0))
def summary(rows):
    for mode in ('bench','G1'):
        for k in OBJECTS:
            for s in ('S0','S1','S2'):
                a=[r for r in rows if (r['mode'],r['object_id'],r['variant'])==(mode,k,s)]
                if not a:continue
                print(mode,k,s,len(a),*[sum(int(x.get(y) or 0) for x in a) for y in ('Y2','Y3','Y4','planning_pass','self_pre','deep_pre')],flush=True)
def main():
    for k in OBJECTS:b.rig_model(k);b.ex.model(k);pocket(k)
    print('verified local mimic and pockets',[(k,pocket(k).tolist()) for k in OBJECTS],flush=True)
    with Pool(8) as pool:
        bench=list(pool.imap(pool_worker,[(k,j,'bench',s) for k in OBJECTS for j in range(10) for s in ('S0','S1','S2')]))
        b.write(HERE/'BENCH.csv',bench);summary(bench)
        for r in bench:
            if r['variant']=='S0':
                old=HIST[r['object_id'],r['scene'],'bench']
                for field in ('Y2','Y3','Y4'):
                    assert int(r[field])==int(old[field]),(r['object_id'],r['scene'],field)
        go=[]
        for k in OBJECTS:
            q={s:[r for r in bench if r['object_id']==k and r['variant']==s] for s in ('S0','S1','S2')}
            for s in ('S1','S2'):
                # No lost lift rate and at least one extra credible transport/place.
                sums=lambda v,field:sum(credible(r,field) for r in v)
                if sums(q[s],'Y2')>=sums(q['S0'],'Y2') and any(sums(q[s],f)>sums(q['S0'],f) for f in ('Y2','Y3','Y4')):
                    go.extend((k,j,'G1',s) for j in range(10))
        print('G1_QUEUE',go,flush=True)
        g1=list(pool.imap(pool_worker,go))
        if g1:
            all_g1=[]
            for k in sorted({r['object_id'] for r in g1}):
                for j in range(10):
                    old=HIST[k,j,'G1']
                    all_g1.append({**{a:old[a] for a in ('object_id','mode','Y2','Y3','Y4','reason','planning_pass','ik_success','self_pre','deep_pre','seed')},'scene':j,'variant':'S0'})
            all_g1.extend(g1);b.write(HERE/'G1.csv',all_g1);summary(all_g1)
    print('TASK_11B_COMPLETE',len(bench),len(g1),flush=True)
def pool_worker(job):return run_one(job)
if __name__=='__main__':main()
