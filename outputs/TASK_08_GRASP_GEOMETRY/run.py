"""Replay frozen TASK07 cases; vary only palm pitch around a horizontal axis."""
import csv
import ctypes as ct
import hashlib
import math
import os
from pathlib import Path
import sys
from multiprocessing import Pool

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
T7 = ROOT/'outputs/TASK_07_HAND_CONTROL'
os.chdir(ROOT)
sys.path.insert(0, str(ROOT/'work/TASK_05_PRIMARY_TAKEOVER'))
import run_primary as p
ex = p.ex
np = ex.np
native = ct.CDLL(os.environ.get('TASK08_MONITOR', '/tmp/task08_monitor.so')).collect
native.argtypes = [ct.c_void_p]*3 + [ct.c_int] + [ct.c_void_p]*7
native.restype = ct.c_int
DT = .0025
DIGITS = ('palm','thumb','index','middle','ring','pinky')
PHASES = {'prelift':slice(2400,2520),'rise':slice(2520,2840),'hold':slice(2840,3280)}


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def run(job):
    c, pitch = job
    k,j,cid = (c[x] for x in ('object_id','scene','candidate'))
    mm,deg = int(c['mm']),int(c['direction_deg'])
    key = f'{k}_{j}_{cid}_{mm}_{deg}'
    truth,est = p.sc[k,j]
    est=est.copy()
    est[:2]+=.001*mm*np.array([math.cos(math.radians(deg)),math.sin(math.radians(deg))])
    base=p.cand[cid]
    candidate=dict(base)
    relative=np.array(base['palm_relative_pose'])
    approach=ex.mat(est[3:])@base['approach_direction']
    # Positive pitch rotates the palm about world z cross horizontal approach,
    # so the approach-aligned palm direction tilts down. Keep approach path fixed.
    axis=np.cross([0,0,1],approach)
    axis/=np.linalg.norm(axis)
    if pitch:
        delta=ex.R.from_rotvec(axis*np.deg2rad(pitch)).as_matrix()
        world_rot=ex.mat(est[3:])
        relative[3:]=ex.quat(world_rot.T@delta@world_rot@ex.mat(relative[3:]))
        candidate['palm_relative_pose']=relative.tolist()
    m0=ex.model(k)
    command,why=ex.plan(m0,est,candidate)
    rec=dict(case_id=key,pitch_deg=pitch,**c)
    rec.update(truth_hash=digest(truth),estimate_hash=digest(est),
               approach_hash=digest(base['approach_direction']),
               position_hash=digest(relative[:3]),
               orientation_quat=','.join(map(str,relative[3:])))
    if why:
        if pitch==0:
            assert c['historical_executed']=='0' and c['historical_reason']==why
        return dict(rec,executed=0,failure_reason=why,Y1=0,Y2=0,Y3=0,Y4=0),[]
    Q,V,H=command
    m,idx=ex.config(k,'P0')
    m=ex.copy.copy(m)
    ex.apply(m,'F1','P0')
    d,initial=ex.init(m,truth,Q[0])
    if c['historical_executed']=='1':
        assert initial==c['historical_initial_hash'], (key,pitch,'initial hash')
    ctrl=np.ascontiguousarray(np.c_[H,Q-V*m.actuator_biasprm[6:,2]/m.actuator_gainprm[6:,0]])
    original_hash=digest(ctrl)
    if pitch==0:assert original_hash==c['historical_control_hash']
    s=np.empty((5200,43)); b=np.zeros((5200,32))
    a=np.zeros((m.ngeom,6)); e=np.zeros((5200,40)); fingers=np.zeros((5200,6,7))
    geo=np.zeros((5200,80))
    warning=native(m._address,d._address,idx.ctypes.data,1,ctrl.ctypes.data,s.ctypes.data,b.ctypes.data,a.ctypes.data,e.ctypes.data,fingers.ctypes.data,geo.ctypes.data)
    assert not warning and abs(d.time-13)<1e-6 and all(np.isfinite(x).all() for x in (s,b,e,a,fingers,geo))
    sc=ex.statistics(k,'new',m,s,b,a,1,key)
    if pitch==0:
        for y in ('Y2','Y3','Y4'):assert sc[y]==int(c['historical_'+y]),(key,y)
        assert sc['failure_reason']==c['historical_reason']
    gap=ex.clearance(k,s[:,18:25])
    rel=np.einsum('nji,nj->ni',s[:,34:].reshape(-1,3,3),s[:,18:21]-s[:,31:34])
    slip=np.linalg.norm(rel-rel[2520],axis=1)*1000
    rise=PHASES['rise']; hold=PHASES['hold']; weight=sc['weight_N']; mass=ex.meta[k]['mass']
    loss=np.flatnonzero(b[2520:3280,1:7].sum(axis=1)<.1)
    opposition_loss=np.flatnonzero(np.minimum(b[2520:3280,2],b[2520:3280,3:7].sum(axis=1))<=.1)
    off=np.flatnonzero((gap[2520:3280]>2)&(b[2520:3280,0]<.01))
    rec.update(executed=1,initial_hash=initial,control_hash=original_hash,
               hand_control_hash=digest(H),**sc)
    rec.update(rise_support_ratio=b[rise,10].mean()/weight,
               rise_table_normal_ratio=b[rise,0].mean()/weight,
               rise_table_z_ratio=geo[rise,0].mean()/weight,
               rise_normal_z_ratio=b[rise,24].mean()/weight,
               rise_tangent_z_ratio=(b[rise,10]-b[rise,24]).mean()/weight,
               rise_force_balance_error_N=abs(b[rise,15].mean()-weight-mass*(s[2840,27]-s[2520,27])/(320*DT)),
               rise_max_clearance_mm=gap[2520:3280].max(),
               rise_max_slip_mm=slip[2520:3280].max(),
               first_hand_contact_loss_s=(2520+loss[0])*DT if len(loss) else '',
               first_opposition_loss_s=(2520+opposition_loss[0])*DT if len(opposition_loss) else '',
               first_clear_liftoff_s=(2520+off[0])*DT if len(off) else '',
               self_pre=int((b[:3280,17]>.01).any()),
               deep_pre=int(ex.span(b[:3280,8]>5,DT)>=.1 or ex.span(b[:3280,8]>3,DT)>=.5))
    details=[]
    for name,t in PHASES.items():
        section=geo[t]
        digit=section[:,8:68].reshape(-1,6,10)
        thumb=digit[:,1,2:5]
        others=digit[:,2:,2:5].sum(axis=1)
        norm=np.linalg.norm(thumb,axis=1)*np.linalg.norm(others,axis=1)
        cosine=(thumb*others).sum(axis=1)/np.maximum(norm,1e-12)
        row=dict(case_id=key,pitch_deg=pitch,phase=name,object_id=k,split=c['split'],Y2=sc['Y2'],
                 hand_z_ratio=b[t,10].mean()/weight,table_z_ratio=section[:,0].mean()/weight,
                 normal_z_ratio=b[t,24].mean()/weight,tangent_z_ratio=(b[t,10]-b[t,24]).mean()/weight,
                 palm_rel_com_x_mm=section[:,4].mean()*1000,palm_rel_com_y_mm=section[:,5].mean()*1000,
                 palm_rel_com_z_mm=section[:,6].mean()*1000,
                 support_force_error_N=abs(b[t,15].mean()-weight-mass*(s[t.stop,27]-s[t.start,27])/((t.stop-t.start)*DT)),
                 opposed_contact_fraction=(norm>.01).mean(),opposition_cosine=cosine[norm>.01].mean() if (norm>.01).any() else '',
                 min_opposition_N=np.minimum(b[t,2],b[t,3:7].sum(axis=1)).min())
        for i,label in enumerate(DIGITS):
            z=digit[:,i]
            row[f'{label}_count']=z[:,0].mean()
            row[f'{label}_normal_N']=z[:,1].mean()
            row[f'{label}_normal_z_N']=z[:,4].mean()
            row[f'{label}_tangent_z_N']=z[:,5].mean()
            row[f'{label}_contact_fraction']=(z[:,0]>0).mean()
            for a0,axis_name in enumerate('xyz'):
                row[f'{label}_contact_rel_com_{axis_name}_mm']=z[:,6+a0].sum()/z[:,1].sum()*1000 if z[:,1].sum()>0 else ''
        for i0,label in enumerate(('touch_pad','distal','palm','other_nonpad')):
            row[f'{label}_count']=section[:,68+2*i0].mean()
            row[f'{label}_normal_N']=section[:,69+2*i0].mean()
        details.append(row)
    return rec,details


def main():
    split=sys.argv[1]
    angles=[float(x) for x in sys.argv[2:]]
    cases=[r for r in csv.DictReader((T7/'CASES.csv').open()) if r['split']==split]
    for k in sorted(ex.meta):ex.model(k)
    for pitch in angles:
        result=[]; details=[]
        with Pool(int(os.environ.get('WORKERS','8'))) as workers:
            for n,(row,detail) in enumerate(workers.imap_unordered(run,[(c,pitch) for c in cases]),1):
                result.append(row);details.extend(detail)
                if n%10==0 or n==len(cases):print(split,pitch,n,len(cases),flush=True)
        for name,records in [('trials',result),('contacts',details)]:
            keys=list(dict.fromkeys(k for r in records for k in r))
            with (OUT/f'{split}_{pitch:+g}_{name}.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(records)

if __name__=='__main__':main()
