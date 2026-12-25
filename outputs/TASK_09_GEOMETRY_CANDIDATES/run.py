"""Frozen G0/G2 comparison. Generation sees only RGB-D and robot hand geometry."""
import csv
import ctypes as ct
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from multiprocessing import Pool

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
T5=ROOT/'outputs/TASK_05_FINAL_PILOT'
W=ROOT/'work/t5'
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'work/TASK_05_PRIMARY_TAKEOVER'))
import run_primary as p
ex=p.ex
np=ex.np
from scipy.stats import qmc
from scipy.special import expit
from poses import nominal
from g2_geometry import Hand, estimate_shape, choose_angles, propose

OBJECTS={'002':('005',102),'004':('009',116),'008':('009',74),'010':('005',74),'021':('006',154)}
DEV={'002':(2,7),'004':(1,6),'008':(1,7)}
# Fixed unseen arrangements, predeclared before development outcomes.
NEW=((307,-266,-13),(321,-286,14),(335,-269,-18),(344,-298,19),(351,-288,-21))
CONDITIONS=(0,5)


def read(path):
    with Path(path).open() as f:return list(csv.DictReader(f))


def write(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def dump(v):
    return json.dumps(v,allow_nan=False,separators=(',',':'))


def proposed_g0(k,obs,x):
    ref,z=OBJECTS[k]
    kw=nominal(ref);kw['z']=z
    for axis,val in zip(['a','z','x','y','roll','pitch'],x[:6]*[13,9,8,10,6,5]):
        kw[axis]=kw.get(axis,0)+val
    kw['aux']=x[6]*.15;kw['dist']=75+8*x[7]
    c=ex.candidate(k,obs,**kw)
    c['hand_pregrasp_6d']=((x[8:14]+1)*np.array([.055,.13,.08,.08,.08,.08])).tolist()
    limits=np.array([1.03,1.57,1.41,1.41,1.41,1.41])
    close=np.array(c['hand_close_6d'])
    c['hand_close_6d']=(close+np.where(x[14:]>0,np.minimum(limits-close,.12),.25)*x[14:]).tolist()
    return c


def observe_new():
    """Only renderer observes true pose; proposals receive point cloud/estimate."""
    records=[];clouds=[]
    for k in OBJECTS:
        m=ex.model(k);cam=m.cam('head_rgbd').id
        opt=ex.mj.MjvOption();opt.geomgroup[5]=0;opt.sitegroup[:]=0
        settled=ex.settle(k,.001)[-1,1:8].copy()
        with ex.mj.Renderer(m,height=720,width=1280) as r:
            for j,(x,y,yaw) in enumerate(NEW):
                truth=settled.copy();truth[:2]=[x*.001,y*.001];truth[3:]=ex.quat(ex.rot(yaw)@ex.mat(truth[3:]))
                d=ex.reset(m,truth);r.update_scene(d,'head_rgbd',scene_option=opt)
                r.enable_depth_rendering();depth=r.render().copy();r.disable_depth_rendering()
                r.enable_segmentation_rendering();seg=r.render().copy();r.disable_segmentation_rendering()
                v,u=np.where((seg[:,:,0]==m.geom('surface').id)&(seg[:,:,1]==int(ex.mj.mjtObj.mjOBJ_GEOM)))
                z=depth[v,u].astype(float)
                assert len(z)>=1024
                cloud=np.c_[(u-639.5)*z/360,(359.5-v)*z/360,-z]@d.cam_xmat[cam].reshape(3,3).T+d.cam_xpos[cam]
                center=(cloud.min(0)+cloud.max(0))/2;center[2]=(cloud[:,2].max()+ex.table_z)/2
                cloud=(cloud[np.random.default_rng(9330+j).choice(len(cloud),1024,replace=False)]-center).astype('f')
                scene=f'N{j}'
                records.append(dict(object_id=k,scene=scene,truth=dump(truth.tolist()),estimate=dump([*center,1,0,0,0]),observation='new_clouds.csv',n_pixels=len(z)))
                clouds.extend(dict(object_id=k,scene=scene,point=i,x=float(q[0]),y=float(q[1]),z=float(q[2])) for i,q in enumerate(cloud))
    write(OUT/'new_scenes.csv',records);write(OUT/'new_clouds.csv',clouds)


def cloud_features(cloud,c):
    cloud=cloud.astype(float)
    palm=np.array(c['palm_relative_pose'])
    R=ex.mat(palm[3:])
    return np.concatenate([np.ptp(cloud,axis=0),cloud.mean(0),cloud.std(0),
                           np.linalg.eigvalsh(np.cov(cloud.T)),np.quantile(cloud,.1,axis=0),np.quantile(cloud,.9,axis=0),
                           palm[:3],R[:,:2].T.ravel(),c['hand_pregrasp_6d'],c['hand_close_6d']])


def prepare(split,audit=False):
    hand=Hand(W/'template.xml',json.load(open(W/'hand.json')))
    if split=='dev':
        scenes=[r for r in read(T5/'scenes.csv') if int(r['scene']) in DEV.get(r['object_id'],())]
        clouds={}
        for r in scenes:
            with np.load(W/r['observation']) as f:clouds[r['object_id'],r['scene']]=f['cloud'].copy()
    else:
        scenes=read(OUT/'new_scenes.csv')
        clouds={}
        for r in read(OUT/'new_clouds.csv'):
            clouds.setdefault((r['object_id'],r['scene']),[]).append([float(r[a]) for a in 'xyz'])
        clouds={k:np.array(v,dtype='f') for k,v in clouds.items()}
    weight=json.load(open(T5/'weights.json'))['FINAL:primary:C-LR:0']
    def score(c,cloud):
        x=cloud_features(cloud,c)
        assert len(x)==39
        return float(expit(((x-weight['mu'])/weight['sd'])@weight['w']+weight['b']))
    candidate_rows=[]
    timings=[]
    for s in scenes:
        k,j=s['object_id'],s['scene']
        obs=np.array(json.loads(s['estimate']));cloud=clouds[k,j]
        if split=='dev':
            samples=qmc.LatinHypercube(20,seed=50500+int(k)).random(200)*2-1
            ids=list(range(int(j),200,10))
        else:
            samples=qmc.LatinHypercube(20,seed=90500+int(k)).random(100)*2-1
            ids=list(range(int(j[1:]),100,5))
        t=perf_counter()
        base=[proposed_g0(k,obs,samples[i]) for i in ids]
        tm0=perf_counter()-t
        if split=='dev':
            for i,c in zip(ids,base):
                old=p.cand[f'{k}_{i:03}']
                for f in old:
                    assert np.allclose(c[f],old[f],atol=1e-13,rtol=0),(k,j,i,f)
        t=perf_counter()
        shape=estimate_shape(cloud,obs[:3],hand.camera_position,ex.table_z)
        angles=choose_angles(shape,hand)
        new=[]
        for slot,c in enumerate(base):
            new.append(propose(shape,hand,obs[:3],ex.table_z,c,angles[slot//4],slot%4))
        tm2=perf_counter()-t
        # Deduplicate exact poses+hand configurations within the 20 slots,
        # leave a missing slot rather than resample.
        seen=set()
        for method in ('G0','G2'):
            for slot,i in enumerate(ids):
                if method=='G0': c,info=base[slot],{}
                else:c,info=new[slot]
                if c is not None:
                    # Numeric tolerance 1e-6 m/rad, 1e-6 quaternion components.
                    signature=tuple(np.round(cloud_features(cloud,c)[18:],6))
                    if method=='G2' and signature in seen:
                        c=None;info['geometry_reject']='duplicate_pose'
                    if method=='G2':seen.add(signature)
                candidate_rows.append(dict(object_id=k,scene=j,method=method,slot=slot,
                                           candidate=f'{k}_{i:03}' if method=='G0' else f'{k}_{j}_G2_{slot:02}',
                                           generated=int(c is not None),angle=c['angle'] if c else '',
                                           score=score(c,cloud) if c else '',pose=dump(c) if c else '',geometry=dump(info)))
        timings.extend([dict(object_id=k,scene=j,method='G0',generation_ms=tm0*1000),
                        dict(object_id=k,scene=j,method='G2',generation_ms=tm2*1000)])
        print(split,k,j,'G2 generated',sum(c is not None for c,_ in new),'angles',angles,flush=True)
    if audit:
        previous=read(OUT/f'{split}_candidates.csv')
        assert len(previous)==len(candidate_rows)
        for old,new in zip(previous,candidate_rows):
            for field in ('object_id','scene','method','slot','candidate','generated','pose','score'):
                assert old[field]==str(new[field]),(field,old[field],new[field])
        rows=[]
        for r in candidate_rows:
            if r['method']=='G2':
                info=json.loads(r['geometry'])
                rows.append({**{k:r[k] for k in ('object_id','scene','slot','candidate','generated')},**info})
        write(OUT/f'{split}_geometry_audit.csv',rows)
        return
    write(OUT/f'{split}_scenes.csv',scenes)
    write(OUT/f'{split}_candidates.csv',candidate_rows)
    write(OUT/f'{split}_generation.csv',timings)


def setup_monitor():
    native=ct.CDLL(os.environ.get('TASK09_MONITOR','/tmp/task08_monitor.so')).collect
    native.argtypes=[ct.c_void_p]*3+[ct.c_int]+[ct.c_void_p]*7
    native.restype=ct.c_int
    return native


def execute(job):
    c,s,mm=job
    k,j=c['object_id'],c['scene']
    deg=int(hashlib.sha256(f'TASK09-90517-{k}-{j}'.encode()).hexdigest()[:8],16)%8*45 if mm else 0
    rec=dict(**{f:c[f] for f in ('object_id','scene','method','slot','candidate','generated','angle','score')},mm=mm,direction_deg=deg)
    if c['generated']=='0':
        return dict(rec,executed=0,reason=json.loads(c['geometry'])['geometry_reject'],planning_ms=0,Y1=0,Y2=0,Y3=0,Y4=0)
    truth=np.array(json.loads(s['truth']));est=np.array(json.loads(s['estimate']))
    est[:2]+=.001*mm*np.array([math.cos(math.radians(deg)),math.sin(math.radians(deg))])
    pose=json.loads(c['pose'])
    t=perf_counter();cmd,why=ex.plan(ex.model(k),est,pose);planning=(perf_counter()-t)*1000
    if why:return dict(rec,executed=0,reason=why,planning_ms=planning,Y1=0,Y2=0,Y3=0,Y4=0)
    Q,V,H=cmd
    m,idx=ex.config(k,'P0');m=ex.copy.copy(m);ex.apply(m,'F1','P0')
    d,initial=ex.init(m,truth,Q[0])
    ctrl=np.ascontiguousarray(np.c_[H,Q-V*m.actuator_biasprm[6:,2]/m.actuator_gainprm[6:,0]])
    states=np.empty((5200,43));b=np.zeros((5200,32))
    a=np.zeros((m.ngeom,6));e=np.zeros((5200,40));f=np.zeros((5200,6,7));g=np.zeros((5200,80))
    t=perf_counter()
    warning=setup_monitor()(m._address,d._address,idx.ctypes.data,1,ctrl.ctypes.data,states.ctypes.data,b.ctypes.data,a.ctypes.data,e.ctypes.data,f.ctypes.data,g.ctypes.data)
    assert not warning and abs(d.time-13)<1e-6 and all(np.isfinite(x).all() for x in (states,b,e,f,g,a))
    sc=ex.statistics(k,'new',m,states,b,a,1,'t9')
    support=b[2520:2840,10].mean()/sc['weight_N']
    return dict(rec,executed=1,reason=sc['failure_reason'],planning_ms=planning,execution_ms=(perf_counter()-t)*1000,
                Y1=sc['Y1'],Y2=sc['Y2'],Y3=sc['Y3'],Y4=sc['Y4'],initial_hash=initial,
                hand_control_hash=hashlib.sha256(H.tobytes()).hexdigest(),
                rise_support_ratio=support,min_opposition_N=sc['min_opposition_N'],
                self_pre=int((b[:3280,17]>.01).any()),
                deep_pre=int(ex.span(b[:3280,8]>5,.0025)>=.1 or ex.span(b[:3280,8]>3,.0025)>=.5),
                max_depth_mm=sc['depth_mm_max'])


def simulate(split):
    candidates=read(OUT/f'{split}_candidates.csv')
    scenes={(r['object_id'],r['scene']):r for r in read(OUT/f'{split}_scenes.csv')}
    for k,j in scenes:ex.model(k)
    jobs=[(c,scenes[c['object_id'],c['scene']],mm) for c in candidates for mm in CONDITIONS]
    # All candidate slots are evaluated for the stated conditions only.
    # No search over additional offsets or poses.
    result=[]
    with Pool(int(os.environ.get('WORKERS','8'))) as pool:
        for i,row in enumerate(pool.imap_unordered(execute,jobs,chunksize=2),1):
            result.append(row)
            if i%50==0 or i==len(jobs):print(split,i,len(jobs),flush=True)
    write(OUT/f'{split}_results.csv',result)

if __name__=='__main__':
    action=sys.argv[1]
    if action=='observe':observe_new()
    elif action=='prepare':prepare(sys.argv[2])
    elif action=='audit':prepare(sys.argv[2],audit=True)
    elif action=='simulate':simulate(sys.argv[2])
