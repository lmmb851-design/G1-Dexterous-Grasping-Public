import csv,json,copy,importlib.util
from pathlib import Path
from multiprocessing import Pool
from scipy.spatial.transform import Rotation as Rot
D=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('routes',D.parent/'TASK_12B_STAGED_APPROACH'/'test_paths.py')
a=importlib.util.module_from_spec(sp);sp.loader.exec_module(a)
b=a.b;np=a.np
base=a.p.base('008')
def generate():
    out={}
    R=b.ex.mat(base['palm_relative_pose'][3:]); P=np.array(base['palm_relative_pose'][:3]); v=np.array(base['approach_direction'])
    # Pivot at the centroid of the old observed four finger contacts; bring
    # that nominal pocket toward the upper edge rather than rotate the wrist in place.
    anchor=np.array([-.0256,-.0189,.0193])
    for a_z in (0,90,-90,180):
        for a_tip in (-45,-25,25,45):
            for h in (0,10,20,30):
                rz=Rot.from_rotvec([0,0,np.deg2rad(a_z)]).as_matrix()
                side=np.cross([0,0,1.],v);side/=np.linalg.norm(side)
                rr=rz@Rot.from_rotvec(side*np.deg2rad(a_tip)).as_matrix()
                # Re-center the opposite-edge counterpart while preserving height.
                target=rz@anchor+np.array([0,0,.001*h])
                c=copy.deepcopy(base);c['palm_relative_pose']=[*(target+rr@(P-anchor)),*b.ex.quat(rr@R)]
                c['approach_direction']=(rr@v).tolist()
                out[f'y{a_z}_tip{a_tip}_edge{h}']=c
    return out
CS=generate(); T=[0,7]
def bench(j,name):
    g=a.p.hist['008',j]; est=np.array(json.loads(g['nominal_pose']));truth=np.array(json.loads(g['true_pose']))
    r,_=b.simulate('008',CS[name],truth,est,'bench')
    return dict(scene=j,candidate=name,**r)
def bench_job(pair):
    return bench(*pair)
def good(r):
    return int(r['Y2'])==1 and int(r['full_hold2'])==1 and not int(r.get('deep_pre') or 0) and not int(r.get('self_pre') or 0)
if __name__=='__main__':
    (D/'CANDIDATES.json').write_text(json.dumps(CS,indent=2))
    b.rig_model('008')
    with Pool(8) as po:
        r=list(po.imap(bench_job,[(0,c) for c in CS],chunksize=2))
        b.write(D/'BENCH_DEV.csv',r)
        top=sorted((z for z in r if good(z)),key=lambda z:(-int(z['Y3']),-int(z['Y4']),float(z['slip_hold_mm'])))
        finalists=[z['candidate'] for z in top[:12]]
        r7=list(po.imap(bench_job,[(7,c) for c in finalists],chunksize=2))
    if r7:b.write(D/'BENCH_CHECK_7.csv',r7)
    (D/'FROZEN_SHORTLIST.json').write_text(json.dumps(finalists,indent=2))
    print('BENCH_DEV',len(CS),len(top),'BENCH_CHECK_7',len(r7),sum(good(z) for z in r7),flush=True)
    a.D=D
    for j in T:
        a.cs={z['candidate']:CS[z['candidate']] for z in (top[:12] if j==0 else r7) if good(z)}
        if a.cs:a.run_scene(j,n_physics=6)
    print('COMPLETE',flush=True)
