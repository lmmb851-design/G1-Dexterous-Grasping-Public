"""Independent translation fixture and matched G1 replay, using frozen TASK05 physics."""
import copy
import csv
import ctypes as ct
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
from functools import lru_cache
from multiprocessing import Pool
from time import perf_counter
import xml.etree.ElementTree as ET
from scipy.interpolate import CubicSpline
from scipy.stats import qmc

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
W=ROOT/'work/t5'
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'work/TASK_05_PRIMARY_TAKEOVER'))
import run_primary as p
import world
ex=p.ex
np=ex.np
mj=ex.mj
DT=.0025
TIME=np.arange(0,15,DT)
N=len(TIME)
MOVE=np.array([0,.100,0])
DIGITS=('thumb','index','middle','ring','pinky')
CHANNELS=('thumb_proximal','thumb_metacarpal','index_proximal','middle_proximal','ring_proximal','pinky_proximal')
MOTOR_LIMIT=np.array([1.03,1.57,1.41,1.41,1.41,1.41])
CLOSE=np.array(ex.hand['close']['target_rad'])
PRE=np.array(ex.hand['preshape']['target_rad'])
F1=np.array([.45,.32,.65,.65,.65,.65])

# Reuse the exact TASK05 object and table MJCF constructor before model compilation.
source=inspect.getsource(world.model.__wrapped__)
namespace=dict(world.__dict__)
exec(source[source.index('def model(k):'):source.index('    m = mj.MjModel')].replace('def model(k):','def build_xml(k):')+'    return x\n',namespace)
build_xml=namespace['build_xml']

native=ct.CDLL(os.environ.get('TASK11_MONITOR','/tmp/task11_monitor.so')).collect
native.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_int,
                 ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p]
native.restype=ct.c_int


def vec(v):return ' '.join(str(float(z)) for z in v)
def read(path):return list(csv.DictReader(open(path)))
def write(path,records):
    fields=list(dict.fromkeys(k for r in records for k in r))
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)


@lru_cache(None)
def rig_model(k):
    tree=build_xml(k);root=tree.getroot();w=root.find('worldbody')
    hand=copy.deepcopy(w.find(".//body[@name='right_base_link']"))
    w.remove(w.find("body[@name='pelvis']"))
    fixture=ET.SubElement(w,'body',name='fixture')
    # Place the fixture before the object so qpos ordering is deterministic.
    w.remove(fixture);w.insert(0,fixture)
    for axis,direction in zip('xyz',np.eye(3)):
        ET.SubElement(fixture,'joint',name='fixture_'+axis,type='slide',axis=vec(direction),range='-.35 .35',damping='40')
    hand.set('pos','0 0 0');hand.set('quat','1 0 0 0');fixture.append(hand)
    act=root.find('actuator')
    for a in list(act)[6:]:act.remove(a)
    for axis in 'xyz':
        ET.SubElement(act,'position',name='fixture_'+axis,joint='fixture_'+axis,kp='30000',kv='450',ctrlrange='-.35 .35',forcerange='-200 200')
    used={g.get('mesh') for g in w.iter('geom') if g.get('mesh')}
    assets=root.find('asset')
    for a in list(assets):
        if a.tag=='mesh' and a.get('name') not in used:assets.remove(a)
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    old=ex.model(k)
    assert m.nu==9 and m.neq==5 and m.nmocap==0
    assert m.joint('object_free').type[0]==mj.mjtJoint.mjJNT_FREE
    # Verify all original hand/target/table collision geometry attributes and joints.
    for g in range(m.ngeom):
        name=m.geom(g).name
        if not (name.startswith('revo_right_') or name.startswith('proxy') or name=='scene_task2_table_top'):continue
        oldg=old.geom(name).id
        for f in ('geom_friction','geom_solref','geom_solimp','geom_contype','geom_conaffinity','geom_size','geom_pos','geom_quat','geom_margin','geom_gap','geom_condim'):
            assert np.allclose(getattr(m,f)[g],getattr(old,f)[oldg],atol=1e-12,rtol=0),(k,name,f)
    for j in range(m.njnt):
        name=m.joint(j).name
        if not name.startswith('right_'):continue
        j0=old.joint(name).id
        for f in ('jnt_axis','jnt_range','jnt_actfrcrange','jnt_stiffness'):
            assert np.array_equal(getattr(m,f)[j],getattr(old,f)[j0]),(name,f)
        for f in ('dof_damping','dof_armature','dof_frictionloss'):
            assert getattr(m,f)[m.jnt_dofadr[j]]==getattr(old,f)[old.jnt_dofadr[j0]]
    for f in ('actuator_gainprm','actuator_biasprm','actuator_ctrlrange','actuator_forcerange'):
        assert np.array_equal(getattr(m,f)[:6],getattr(old,f)[:6])
    assert np.array_equal(m.eq_data,old.eq_data)
    assert m.nexclude==old.nexclude
    for f in ('body_mass','body_inertia','body_ipos'):
        assert np.allclose(getattr(m,f)[m.body('target').id],getattr(old,f)[old.body('target').id],atol=1e-12,rtol=0)
    assert np.array_equal(m.opt.gravity,old.opt.gravity) and m.opt.timestep==old.opt.timestep
    ex.apply(m,'F1','P0')
    return m


def sm(t):return ex.sm(t)
def win(a,b):return slice(round(a/DT),round(b/DT))
def pose_world(est,c):
    o=ex.mat(est[3:]);rel=np.array(c['palm_relative_pose'])
    target=est[:3]+o@rel[:3]
    R=o@ex.mat(rel[3:])
    v=o@np.array(c['approach_direction'])*c['pregrasp_distance']
    return target,R,v


def hand_commands(c):
    pre=np.array(c['hand_pregrasp_6d']);close=np.array(c['hand_close_6d'])
    rate=np.array(ex.hand['close']['slew_rate_rad_s'])*2.2
    t=TIME[:,None]
    H=sm((t-1.3)/.9)*pre+np.minimum(np.maximum(t-2.6,0)*rate,close-pre)
    H-=np.minimum(np.maximum(t-11.4,0)*np.array(ex.hand['preshape']['slew_rate_rad_s']),close)
    assert H.min()>-1e-6 and np.all(H.max(axis=0)<=MOTOR_LIMIT+1e-8)
    return H


def wrist_path(target,v):
    t=TIME[:,None]
    lift=np.array([0,0,.050])
    return target-v+sm((t-1.5)/.9)*v+sm((t-6.3)/1.0)*lift+sm((t-9.3)/1.2)*MOVE-sm((t-10.6)/.8)*(lift+[0,0,.002])-sm((t-12.65)/.75)*v


def arm_plan(m,est,c,target,R,v):
    lift=np.array([0,0,.050]);dest=target+MOVE-[0,0,.002]
    q,why=ex.ik(m,[target-v,target,target+lift,target+MOVE+lift,dest,dest-v],R)
    if q is None:return None,why,False
    spline=CubicSpline(np.arange(61),q)
    t=TIME
    Q=spline(12*sum(sm((t-a)/(b-a)) for a,b in [(1.5,2.4),(6.3,7.3),(9.3,10.5),(10.6,11.4),(12.65,13.4)]))
    start=ex.via(q[0])[-2]
    Q[t<1.3]=start+sm(t[t<1.3,None]/1.3)*(q[0]-start)
    if (Q<m.jnt_range[:7,0]).any() or (Q>m.jnt_range[:7,1]).any():return None,'joint_limit',True
    d=ex.reset(m,est);obj=m.body('target').id
    for n in range(0,N,12):
        if 2.4<t[n]<6.3 or 7.3<t[n]<9.3 or 11.4<t[n]<12.65:continue
        d.qpos[:7]=Q[n];mj.mj_fwdPosition(m,d)
        for con in d.contact:
            if con.dist>0:continue
            ids=m.geom_bodyid[con.geom]
            if obj in ids and (t[n]>=1.5 or m.geom('scene_task2_table_top').id in con.geom):continue
            return None,'collision:'+'+'.join(m.body(i).name for i in ids),True
    V=np.gradient(Q,DT,axis=0)
    return Q-V*m.actuator_biasprm[6:,2]/m.actuator_gainprm[6:,0],'',True


def classes(m):
    a=np.full(2*m.ngeom,-1,dtype=np.int32)
    for i in range(m.ngeom):
        name=m.geom(i).name
        if name.startswith('revo_right_'):
            a[i]=['','base',*DIGITS].index(name.split('_')[2])
            a[m.ngeom+i]=int('_touch_' in name)
        elif name.startswith('proxy'):a[i]=7
        elif name=='scene_task2_table_top':a[i]=0
        elif m.body(m.geom_bodyid[i]).name.startswith('right_wrist_'):a[i]=-2
    return a


def span(mask):
    x=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    return max(x[1::2]-x[::2],default=0)*DT


def evaluate(k,s,b,pads,truth,est,target,R,path):
    gap=ex.clearance(k,s[:,:7])
    hand=b[:,1:7].sum(1);tab=b[:,0];hit=b[:,7]>.01
    grip=win(6,6.3);rise=win(6.3,7.3);air=win(7.3,8.4);hold2=win(7.3,9.3);carry=win(9.3,10.5);end=win(14,15)
    rel=np.einsum('nji,nj->ni',s[:,16:].reshape(-1,3,3),s[:,:3]-s[:,13:16])
    slip=np.linalg.norm(rel-rel[air.start],axis=1)*1000
    clamp=np.minimum(b[grip,2],b[grip,3:7].sum(1)).min()
    y1=clamp>.1 and not hit[:grip.stop].any()
    y2=y1 and gap[air].min()>=30 and hand[air].min()>.1 and tab[air].max()<.01 and slip[air].max()<=5 and not hit[:air.stop].any()
    full2=y2 and gap[hold2].min()>=30 and hand[hold2].min()>.1 and tab[hold2].max()<.01 and slip[hold2].max()<=5 and not hit[:hold2.stop].any()
    travel=np.linalg.norm(s[carry.stop-1,:2]-s[carry.start,:2])*1000
    y3=y2 and gap[hold2.start:carry.stop].min()>=30 and travel>=80 and hand[carry].min()>.1 and tab[carry].max()<.01 and not hit[:carry.stop].any()
    goal=truth[:2]+MOVE[:2]
    error=np.linalg.norm(s[end,:2]-goal,axis=1).max()*1000
    wander=np.linalg.norm(s[end,:3]-s[-1,:3],axis=1).max()*1000
    angle=np.degrees(2*np.arccos(np.clip(abs(s[end,3:7]@s[-1,3:7]),0,1))).max()
    stable=wander<=2 and angle<=3 and tab[end].min()>.01 and hand[end].max()<.01
    land=np.flatnonzero(tab[carry.stop:round(11.4/DT)]>.01)
    controlled=len(land)>0 and hand[carry.stop+land[0]]>.1
    y4=y3 and stable and error<=30 and not hit.any() and controlled
    why='ok' if y4 else 'unexpected_collision' if hit.any() else 'no_opposition' if not y1 else 'lift_or_hold' if not y2 else 'lost_in_transit' if not y3 else 'placement'
    actual_R=s[grip,16:].reshape(-1,3,3)
    angle_err=np.rad2deg(np.arccos(np.clip((np.einsum('nij,ij->n',actual_R,R)-1)/2,-1,1)))
    pad={}
    for i,digit in enumerate(DIGITS):
        f=pads[hold2,i]
        pad[f'{digit}_pad_N']=f[:,0].mean()
        for j,a in enumerate('xyz'):pad[f'{digit}_contact_obj_{a}_mm']=f[:,1+j].sum()/f[:,0].sum()*1000 if f[:,0].sum()>0 else ''
    result=dict(Y1=int(y1),Y2=int(y2),Y3=int(y3),Y4=int(y4),full_hold2=int(full2),
                full_action=int(y4 and full2),reason=why,min_opposition_N=clamp,max_lift_clearance_mm=gap[rise.start:hold2.stop].max(),hold_min_mm=gap[hold2].min(),travel_mm=travel,
                slip_hold_mm=slip[hold2].max(),slip_carry_mm=slip[carry].max(),placement_error_mm=error,
                rise_support_ratio=b[rise,9].mean()/(ex.meta[k]['mass']*9.81),hold_support_N=b[hold2,9].mean(),
                self_pre=int((b[:hold2.stop,11]>.01).any()),self_any=int((b[:,11]>.01).any()),
                depth_peak_mm=b[:,8].max(),deep_pre=int(span(b[:hold2.stop,8]>5)>=.1 or span(b[:hold2.stop,8]>3)>=.5),
                deep_any=int(span(b[:,8]>5)>=.1 or span(b[:,8]>3)>=.5),
                hold_pos_error_mm=np.linalg.norm(s[grip,13:16]-target,axis=1).mean()*1000,
                hold_rot_error_deg=angle_err.mean(),path_pos_error_mm=np.linalg.norm(s[:,13:16]-path,axis=1).max()*1000,
                **pad)
    hitsteps=np.flatnonzero(b[:,13])
    if len(hitsteps):result['first_hit_geom_ids']=','.join(map(str,b[hitsteps[0],13:15].astype(int)-1))
    return result


def simulate(k,c,truth,est,mode,screenshot=False):
    target,R,v=pose_world(est,c)
    path=wrist_path(target,v)
    if mode=='bench':
        m=copy.copy(rig_model(k))
        m.body_pos[m.body('fixture').id]=target-v
        m.body_quat[m.body('right_base_link').id]=ex.quat(R)
        d=mj.MjData(m);mj.mj_setConst(m,d)
        oq=m.joint('object_free').qposadr[0];ov=m.joint('object_free').dofadr[0]
        d.qpos[oq:oq+7]=truth;mj.mj_forward(m,d)
        base=path-(target-v)
        # Initial pregrasp cannot interpenetrate the object, table or fingers.
        cls=classes(m)
        for con in d.contact:
            x,y=map(int,con.geom)
            if con.dist<-.0001 and (1<=cls[x]<=6 or 1<=cls[y]<=6):
                return dict(executed=0,ik_success='',planning_pass='',reason='initial_penetration',Y1=0,Y2=0,Y3=0,Y4=0,full_hold2=0),None
        ik=True
    else:
        m=copy.copy(ex.model(k));ex.apply(m,'F1','P0')
        base,why,ik=arm_plan(m,est,c,target,R,v)
        if why:return dict(executed=0,ik_success=int(ik),planning_pass=0,reason=why,Y1=0,Y2=0,Y3=0,Y4=0,full_hold2=0),None
        d=ex.reset(m,truth)
        d.qpos[:7]=ex.via(np.zeros(7))[-2];d.ctrl[6:]=d.qpos[:7];mj.mj_forward(m,d)
        oq=m.joint('object_free').qposadr[0];ov=m.joint('object_free').dofadr[0]
        cls=classes(m)
    H=hand_commands(c);ctrl=np.ascontiguousarray(np.c_[H,base])
    s=np.zeros((N,25));b=np.zeros((N,20));pads=np.zeros((N,5,4));snap=np.zeros(m.nq+m.nv)
    assert not d.xfrc_applied.any() and not d.qfrc_applied.any()
    err=native(m._address,d._address,N,cls.ctypes.data,m.body('right_base_link').id,m.body('target').id,int(oq),int(ov),
               ctrl.ctypes.data,s.ctypes.data,b.ctypes.data,pads.ctypes.data,round(8.85/DT),snap.ctypes.data)
    assert not d.xfrc_applied.any() and not d.qfrc_applied.any()
    if err or not np.isfinite(s).all():return dict(executed=0,ik_success=int(ik) if mode=='G1' else '',planning_pass=int(ik) if mode=='G1' else '',reason=f'numeric_warning_{err}',Y1=0,Y2=0,Y3=0,Y4=0,full_hold2=0),None
    assert abs(d.time-15)<1e-6
    result=evaluate(k,s,b,pads,truth,est,target,R,path)
    result.update(executed=1,ik_success=int(ik) if mode=='G1' else '',planning_pass=1 if mode=='G1' else '')
    if 'first_hit_geom_ids' in result:
        result['first_hit_pair']='+' .join(m.geom(int(i)).name or m.body(m.geom_bodyid[int(i)]).name for i in result['first_hit_geom_ids'].split(','))
    return result,(m,snap) if screenshot else None


def historical_seeds(k):
    history=ROOT/'work/TASK_05_PRIMARY_TAKEOVER'
    rows=[json.loads(line) for fn in ('primary.jsonl','accept.jsonl') for line in open(history/fn)]
    winrows=[r for r in rows if r[0]==k and r[6]==1]
    counts={}
    for r in winrows:counts[r[2]]=counts.get(r[2],0)+1
    ordered=sorted(winrows,key=lambda r:(-counts[r[2]],r[3],r[2],r[4]))
    seen=set();out=[]
    for r in ordered:
        if r[2] in seen:continue
        seen.add(r[2])
        truth,est=p.sc[k,r[1]];est=est.copy()
        theta=math.radians(r[4]);est[:2]+=.001*r[3]*np.array([math.cos(theta),math.sin(theta)])
        c=copy.deepcopy(p.cand[r[2]])
        target,R,v=pose_world(est,c)
        o=ex.mat(truth[3:])
        c['palm_relative_pose']=[*(o.T@(target-truth[:3])),*ex.quat(o.T@R)]
        c['approach_direction']=(o.T@v/np.linalg.norm(v)).tolist()
        c['source']=f'TASK05_Y2_{r[2]}_{r[1]}_{r[3]}_{r[4]}'
        out.append(c)
        if len(out)>=12:break
    return out


def geometry_seeds(k):
    # Geometry-specific seed family, not reused G0 scoring.
    dims=np.array(ex.meta[k]['dims'])
    truth=p.sc[k,'0'][0]
    out=[]
    # Reuse the prior sidewall reference frame, adapted to measured side widths.
    for angle in ([60,80,100,120] if k in ('002','021') else [0,45,90,135]):
        for height in ([.55,.75] if dims[2]>.12 else [.7,.9]):
            c=ex.candidate(k,truth,a=angle,z=float(dims[2]*height*1000),y=-10,x=-5,
                           scale=.85 if k in ('002','021','010') else .95,aux=0,dist=80)
            c.pop('angle',None);c['source']='geometry_sidewall_or_narrow_edge'
            out.append(c)
    return out


def modify(c,x,local):
    c=copy.deepcopy(c);pose=np.array(c['palm_relative_pose']);R=ex.mat(pose[3:])
    app=np.array(c['approach_direction']);side=np.cross([0,0,1],app);side/=max(np.linalg.norm(side),1e-10)
    depth=R@np.array([0,0,1.]);depth[2]=0
    if np.linalg.norm(depth)<1e-6:depth=app.copy();depth[2]=0
    depth/=np.linalg.norm(depth)
    pose[:3]+=np.array([0,0,x[0]*(.012 if local else .026)])+depth*x[1]*(.009 if local else .020)+side*x[2]*(.008 if local else .018)
    dR=ex.rot(x[3]*(8 if local else 20))@ex.rot(x[4]*(5 if local else 12),'y')
    pose[3:]=ex.quat(dR@R);c['palm_relative_pose']=pose.tolist()
    c['approach_direction']=(dR@app).tolist()
    pre=np.clip(np.array(c['hand_pregrasp_6d'])+x[5:11]*(.06 if local else .12),0,MOTOR_LIMIT)
    close=np.clip(np.array(c['hand_close_6d'])+x[11:17]*(.12 if local else .25),pre,MOTOR_LIMIT)
    c['hand_pregrasp_6d']=pre.tolist();c['hand_close_6d']=close.tolist()
    c['source']='local' if local else 'coarse'
    return c


def search_job(job):
    k,i,c=job
    truth=p.sc[k,'0'][0]
    r,_=simulate(k,c,truth,truth,'bench')
    return dict(object_id=k,trial=i,**r,parameters=json.dumps(c))


def ranking(r):
    # No penetration-supported or self-collision-assisted winners.
    credible=int(r.get('executed',0)==1 and r.get('deep_pre',1)==0 and r.get('self_pre',1)==0)
    return (credible*r['Y2'],credible*r['Y3']*r['full_hold2'],credible*r['Y4']*r['full_hold2'],credible*r['full_hold2'],
            credible,r['Y1'],min(float(r.get('hold_min_mm',-1000)),50),
            -min(float(r.get('slip_hold_mm',1000)),1000),float(r.get('rise_support_ratio',-10)))


def search():
    results=[];best={}
    for k in sorted(ex.meta):
        rig_model(k)
    with Pool(int(os.environ.get('WORKERS','8'))) as pool:
        for k in sorted(ex.meta):
            seeds=historical_seeds(k)+geometry_seeds(k)
            samp=qmc.LatinHypercube(17,seed=11000+int(k)).random(84)*2-1
            candidates=seeds+[modify(seeds[i%len(seeds)],x,False) for i,x in enumerate(samp)]
            # First test actual historical and geometry seeds; stop early on a full credible pick/place.
            tested=[]
            for start,stop in [(0,len(seeds)),(len(seeds),len(candidates))]:
                if tested and ranking(max(tested,key=ranking))[:4]==(1,1,1,1):break
                chunk=pool.map(search_job,[(k,i,candidates[i]) for i in range(start,stop)],chunksize=2)
                tested.extend(chunk)
                print(k,'search',len(tested),'Y2',sum(r['Y2'] for r in tested),'Y4',sum(r['Y4'] for r in tested),flush=True)
            winner=max(tested,key=ranking)
            if ranking(winner)[:4]!=(1,1,1,1):
                top=sorted(tested,key=ranking,reverse=True)[:8]
                n=200-len(tested)
                sample=qmc.LatinHypercube(17,seed=11100+int(k)).random(n)*2-1
                jobs=[(k,len(tested)+i,modify(json.loads(top[i%len(top)]['parameters']),x,True)) for i,x in enumerate(sample)]
                for start in range(0,n,24):
                    tested.extend(pool.map(search_job,jobs[start:start+24],chunksize=2))
                    winner=max(tested,key=ranking)
                    print(k,'refine',len(tested),'Y2',sum(r['Y2'] for r in tested),'Y4',sum(r['Y4'] for r in tested),flush=True)
                    if ranking(winner)[:4]==(1,1,1,1):break
            best[k]=dict(trial=winner['trial'],parameters=json.loads(winner['parameters']),credible_Y2=int(ranking(winner)[0]),search_Y4=winner['Y4'],search_n=len(tested))
            results.extend(tested)
            write(OUT/'SEARCH.csv',results)
            (OUT/'BEST.json').write_text(json.dumps(best,indent=2)+'\n')
            print(k,'best',best[k],flush=True)


def repetition_job(job):
    k,j,c,mode=job
    est=p.sc[k,str(j)][0].copy()
    rng=np.random.default_rng(11200+int(k)*10+j)
    offset=rng.uniform(-.003,.003,2);yaw=float(rng.uniform(-3,3))
    truth=est.copy();truth[:2]+=offset;truth[3:]=ex.quat(ex.rot(yaw)@ex.mat(truth[3:]))
    r,shot=simulate(k,c,truth,est,mode,screenshot=(mode=='bench'))
    snap=json.dumps(shot[1].tolist()) if shot else ''
    return dict(object_id=k,scene=j,mode=mode,seed=11200+int(k)*10+j,offset_x_mm=offset[0]*1000,offset_y_mm=offset[1]*1000,yaw_error_deg=yaw,
                nominal_pose=json.dumps(est.tolist()),true_pose=json.dumps(truth.tolist()),snapshot=snap,
                reference=json.dumps(c),**r)


def repeat():
    best=json.load(open(OUT/'BEST.json'))
    for k in best:rig_model(k);ex.model(k)
    jobs=[(k,j,v['parameters'],mode) for k,v in best.items() if v['credible_Y2'] for j in range(10) for mode in ('bench','G1')]
    with Pool(int(os.environ.get('WORKERS','8'))) as pool:
        rr=pool.map(repetition_job,jobs,chunksize=1)
    write(OUT/'REPEAT.csv',rr)


if __name__=='__main__':
    if sys.argv[1]=='search':search()
    elif sys.argv[1]=='repeat':repeat()
