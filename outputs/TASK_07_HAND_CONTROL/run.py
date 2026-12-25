"""Replay TASK05 cases with frozen F1 and a digit-wise contact monitor."""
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
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / 'work/TASK_05_PRIMARY_TAKEOVER'))
import run_primary as p
ex = p.ex
np = ex.np
native = ct.CDLL(os.environ.get('TASK07_MONITOR', '/tmp/task07_monitor.so')).collect
native.argtypes = [ct.c_void_p] * 3 + [ct.c_int] + [ct.c_void_p] * 6
native.restype = ct.c_int
DT = .0025
DIGITS = ['palm', 'thumb', 'index', 'middle', 'ring', 'pinky']


def classify(s, b, gap, sc):
    # Objective stage indicators, retaining uncertainty about causal mechanism.
    if sc['Y2']:
        return 'Y2_success'
    lift = slice(2520, 3280)
    if not sc['Y1']:
        if (b[:2520, 17] > .01).any():
            return 'pregrasp_self_collision_associated'
        if sc['failure_reason'] == 'no_opposition':
            return 'no_effective_opposition'
        return 'pregrasp_other_or_unknown'
    g = gap[lift]
    hand = b[lift, 1:7].sum(axis=1)
    table = b[lift, 0]
    off = (g > 2) & (table < .01)
    off30 = (g >= 30) & (table < .01)
    if not off.any():
        return 'grasp_no_clear_liftoff'
    first = np.flatnonzero(off30)
    if len(first) and ((g[first[0]:] < 30) | (hand[first[0]:] < .1)).any():
        return 'lift_then_clearance_or_contact_loss'
    if (b[:3280, 17] > .01).any():
        return 'self_collision_associated_after_grasp'
    return 'liftoff_but_stable_hold_failed'


def run(case_mode):
    c, mode = case_mode
    k,j,cid = (c[x] for x in ('object_id','scene','candidate'))
    mm,deg = int(c['mm']),int(c['direction_deg'])
    key = f'{k}_{j}_{cid}_{mm}_{deg}'
    rec = dict(case_id=key, mode=mode, **c)
    truth, est = p.sc[k,j]
    est = est.copy()
    est[:2] += .001 * mm * np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
    cmd, why = ex.plan(ex.model(k), est, p.cand[cid])
    if why:
        assert c['historical_executed'] == '0' and c['historical_reason']==why
        return dict(rec, executed=0, failure_reason=why, stage='planning_reject'), []
    Q,V,H = cmd
    m,idx = ex.config(k,'P0')
    m = ex.copy.copy(m)
    ex.apply(m,'F1','P0')
    d,initial = ex.init(m,truth,Q[0])
    assert initial == c['historical_initial_hash']
    ctrl = np.ascontiguousarray(np.c_[H,Q-V*m.actuator_biasprm[6:,2]/m.actuator_gainprm[6:,0]])
    original_hash = hashlib.sha256(ctrl.tobytes()).hexdigest()
    assert original_hash == c['historical_control_hash']
    s = np.empty((5200,43)); b = np.zeros((5200,32))
    a = np.zeros((m.ngeom,6)); e = np.zeros((5200,40)); fingers = np.zeros((5200,6,7))
    warning = native(m._address,d._address,idx.ctypes.data,1,ctrl.ctypes.data,s.ctypes.data,b.ctypes.data,a.ctypes.data,e.ctypes.data,fingers.ctypes.data)
    assert not warning and abs(d.time-13)<1e-6 and all(np.isfinite(x).all() for x in (s,b,e,a,fingers))
    sc = ex.statistics(k,'new',m,s,b,a,1,key)
    if mode=='F1':
        for y in ('Y2','Y3','Y4'):
            assert sc[y] == int(c['historical_'+y]), (key,y,sc[y],c['historical_'+y])
        assert sc['failure_reason']==c['historical_reason'], (key,sc['failure_reason'],c['historical_reason'])
    gap = ex.clearance(k,s[:,18:25])
    rel = np.einsum('nji,nj->ni',s[:,34:].reshape(-1,3,3),s[:,18:21]-s[:,31:34])
    slip = np.linalg.norm(rel-rel[2520],axis=1)*1000
    acc = np.gradient(s[:,25:28],DT,axis=0)
    lim = m.jnt_actfrcrange[m.actuator_trnid[:6,0],1]
    addr = m.jnt_qposadr[m.actuator_trnid[:6,0]]
    hold = slice(2400,2520); lift=slice(2520,2840); air=slice(2840,3280)
    rec.update(executed=1,initial_hash=initial,control_hash=hashlib.sha256(ctrl.tobytes()).hexdigest(),
               stage=classify(s,b,gap,sc),**sc)
    rec.update(max_lift_mm=gap[2520:3280].max(), gap_hold_min_mm=gap[air].min(),
               max_lift_slip_mm=slip[2520:3280].max(),
               hold_thumb_N=b[hold,2].mean(),hold_fingers_N=b[hold,3:7].sum(axis=1).mean(),
               hold_hand_z_N=b[hold,10].mean(),lift_hand_z_N=b[lift,10].mean(),
               lift_table_N=b[lift,0].mean(),lift_accel_z_mean=acc[lift,2].mean(),
               lift_accel_z_peak=abs(acc[lift,2]).max(),
               self_pre=int((b[:3280,17]>.01).any()),
               deep_pre=int(ex.span(b[:3280,8]>5,DT)>=.1 or ex.span(b[:3280,8]>3,DT)>=.5),
               max100_N=np.convolve(b[:,11],np.ones(40)/40,'valid').max())
    for i in range(6):
        rec[f'hold_q{i}']=s[hold,addr[i]].mean()
        rec[f'hold_target{i}']=ctrl[hold,i].mean()
        rec[f'hold_tau{i}']=e[hold,i].mean()
        rec[f'hold_sat{i}']=(e[hold,i]>=lim[i]-1e-7).mean()
        rec[f'hold_digit{i}_normal_N']=fingers[hold,i,1].mean()
    # Sample diagnostics at 25 ms, covering closing, lift, and hold. Eligibility
    # and outcome summaries above use every 2.5 ms simulation step.
    detail=[]
    for i in range(1040,3280,10):
        row=dict(case_id=key,mode=mode,time_s=i*DT,phase='close' if i<2320 else 'prelift_hold' if i<2520 else 'lift' if i<2840 else 'air_hold',
                 clearance_mm=gap[i],relative_slip_mm=slip[i],weight_N=sc['weight_N'],
                 table_normal_N=b[i,0],hand_z_N=b[i,10],self_normal_N=b[i,17],depth_mm=b[i,8])
        for j0 in range(3):
            row[f'object_accel_{j0}_m_s2']=acc[i,j0]
        for j0 in range(6):
            row[f'target_{j0}_rad']=ctrl[i,j0]
            row[f'actual_{j0}_rad']=s[i,addr[j0]]
            row[f'torque_{j0}_Nm']=e[i,j0]
            x=fingers[i,j0]; digit=DIGITS[j0]
            for name,val in zip(('count','normal_N','tangent_N','vertical_N'),x[:4]):
                row[f'{digit}_{name}']=val
            for l,name in enumerate('xyz'):
                row[f'{digit}_contact_{name}_m']=x[4+l]/x[1] if x[1]>.01 else ''
        detail.append(row)
    return rec,detail


def main():
    split, mode=sys.argv[1:3]
    assert split in ('debug','validation') and mode == 'F1'
    cases=[r for r in csv.DictReader((OUT/'CASES.csv').open()) if r['split']==split]
    for k in sorted(ex.meta):ex.model(k)
    result=[]; detail=[]
    with Pool(int(os.environ.get('WORKERS','8'))) as workers:
        for n,(row,trace) in enumerate(workers.imap_unordered(run,[(c,mode) for c in cases]),1):
            result.append(row); detail.extend(trace)
            if n%5==0 or n==len(cases):print(split,mode,n,len(cases),flush=True)
    for name,rows in [('trials',result),('trace',detail)]:
        keys=list(dict.fromkeys(k for r in rows for k in r))
        with (OUT/f'{split}_{mode}_{name}.csv').open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=keys);wr.writeheader();wr.writerows(rows)

if __name__=='__main__':main()
