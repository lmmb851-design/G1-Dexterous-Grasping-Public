import ctypes as ct, copy, os, sys, hashlib, multiprocessing as mp, csv
from execute import *
from freeze import S
from time import perf_counter

native = ct.CDLL("./monitor.so").collect
native.argtypes = [ct.c_void_p] * 3 + [ct.c_int] + [ct.c_void_p] * 5
native.restype = ct.c_int
groups = ["P0", "P1", "P2", "P3", "P4L", "P4H"]
Y = ["Y1", "Y2", "Y3", "Y4"]
rows = {
    r["trial_id"]: r
    for r in csv.DictReader(open(S / "GRASP_RESULTS.csv"))
    if r["executed"] == "1"
}
cases = [r["trial_id"] for r in csv.DictReader(open("CASES.csv"))]
parents = [r["parent"] for r in csv.DictReader(open("CANDIDATES.csv"))]
review = {r["trial_id"]: r for r in csv.DictReader(open(S / "TABLES/review.csv"))}


@lru_cache(6)
def config(k, group):
    m = copy.copy(model(k))
    idx = np.zeros(2 * m.ngeom + 1, "i")
    idx[m.ngeom] = m.body("right_base_link").id
    idx[: m.ngeom] = -1
    for i in range(m.ngeom):
        g = m.geom(i)
        n = g.name
        if n.startswith("revo_right_"):
            idx[i] = ["", "base", "thumb", "index", "middle", "ring", "pinky"].index(
                n.split("_")[2]
            )
            idx[m.ngeom + 1 + i] = int("_touch_" in n)
            if group == "P3":
                m.geom_solref[i, 0] = 0.006
            if group.startswith("P4"):
                m.geom_friction[i, 0] *= 0.8 if group == "P4L" else 1.2
        elif n.startswith("proxy"):
            idx[i] = 7
        elif n == "scene_task2_table_top":
            idx[i] = 0
        elif m.body(m.geom_bodyid[i]).name.startswith("right_wrist_"):
            idx[i] = -2
    if group == "P1":
        m.opt.timestep = 0.00125
    if group == "P2":
        m.opt.iterations = 240
        m.opt.tolerance = 1e-10
        m.opt.ls_iterations = 160
        m.opt.ls_tolerance = 0.001
        m.opt.noslip_iterations = 24
        m.opt.noslip_tolerance = 1e-8
    return m, idx


def init(m, p, q):
    d = reset(m, p)
    d.qpos[:7] = q
    d.ctrl[6:] = q
    mj.mj_forward(m, d)
    state = np.empty(mj.mj_stateSize(m, mj.mjtState.mjSTATE_INTEGRATION))
    mj.mj_getState(m, d, state, mj.mjtState.mjSTATE_INTEGRATION)
    return d, hashlib.sha256(state.tobytes()).hexdigest()


def span(mask, step):
    t = np.flatnonzero(np.diff(np.r_[False, mask, False].astype("i")))
    return round(max(t[1::2] - t[::2], default=0) * step, 6)


def statistics(k, group, m, s, b, a, sub, uid):
    tick = m.opt.timestep
    coarse = s[::sub]
    f = b[::sub, :8]
    z = dict(q=coarse[:, :25], palm=coarse[:, 31:], speed=coarse[:, 25:31], forces=f)
    sc = score(k, z)
    t = np.flatnonzero(f[3720:, 0] > 0.01)
    strict = int(
        sc["place_success"]
        and len(t) > 0
        and t[0] <= 280
        and f[3720 + t[0], 1:7].sum() > 0.1
    )
    result = {
        **dict(
            zip(
                Y,
                [
                    sc["grasp_success"],
                    sc["lift_success"],
                    sc["transport_success"],
                    strict,
                ],
            )
        ),
        **{
            key: val
            for key, val in sc.items()
            if key
            not in ("final_pose", "grasp_success", "lift_success", "transport_success")
        },
    }
    air = b[2840 * sub : 3280 * sub]
    lift = s[2520 * sub : 3280 * sub, 25:28]
    approach = b[: 3280 * sub]
    dep = b[:, 8]
    active = b[:, 11] > 0.01
    for n, h in [
        ("depth_mm", dep),
        ("normal_N", b[:, 11]),
        ("tangent_N", b[:, 9]),
        ("hand_z_N", b[:, 10]),
        ("lift_speed_m_s", np.linalg.norm(lift, axis=1)),
        ("lift_accel_m_s2", np.linalg.norm(np.diff(lift, axis=0), axis=1) / tick),
    ]:
        result[n + "_max"] = float(h.max())
        result[n + "_p95"], result[n + "_p99"] = np.percentile(h, [95, 99])
    for n, j in [
        ("pad", 12),
        ("nonpad", 13),
        ("palm", 14),
        ("wrist", 16),
        ("self", 17),
        ("table_hand", 18),
    ]:
        result[n + "_s"] = np.count_nonzero(b[:, j] > 0.01) * tick
        result[n + "_peak_N"] = b[:, j].max()
        result[n + "_through_Y2_s"] = np.count_nonzero(approach[:, j] > 0.01) * tick
    for n, j in [("pad", 25), ("nonpad", 26), ("palm", 27), ("wrist", 28)]:
        result[n + "_depth_mm"] = b[:, j].max()
    for threshold in [0, 1, 3, 5]:
        result[f"over{threshold}_s"] = np.count_nonzero(dep > threshold) * tick
        result[f"longest{threshold}_s"] = span(dep > threshold, tick)
    if active.any():
        result["active_p95_mm"], result["active_p99_mm"] = np.percentile(
            dep[active], [95, 99]
        )
    weight = meta[k]["mass"] * 9.81
    net = air[:, 15] - weight
    dg = np.argmax(a[:, 0])
    result.update(
        weight_N=weight,
        air_net_z_N=net.mean(),
        air_hand_z_N=air[:, 10].mean(),
        air_hand_normal_z_N=air[:, 24].mean(),
        air_tangential_z_N=(air[:, 10] - air[:, 24]).mean(),
        air_wrist_z_N=air[:, 29].mean(),
        air_hand_normal_N=air[:, 11].mean(),
        air_tangent_N=air[:, 9].mean(),
        air_depth_mean_mm=air[:, 8].mean(),
        air_depth_max_mm=air[:, 8].max(),
        air_pad_fraction=(air[:, 12] > 0.01).mean(),
        air_palm_fraction=(air[:, 14] > 0.01).mean(),
        air_table_N=air[:, 0].mean(),
        through_Y2_longest5_s=span(approach[:, 8] > 5, tick),
        through_Y2_longest3_s=span(approach[:, 8] > 3, tick),
        through_Y2_longest_highforce_s=span(approach[:, 11] > 250, tick),
        through_Y2_speed_max=np.linalg.norm(s[: 3280 * sub, 25:28], axis=1).max(),
        max_single_normal_N=b[:, 22].max(),
        max_single_tangent_N=b[:, 23].max(),
        peak_geom=m.geom(dg).name if a[dg, 0] > 0 else "none",
        peak_time_s=dep.argmax() * tick,
        iterations_max=int(b[:, 19].max()),
        iterations_mean=b[:, 19].mean(),
        iter_cap_steps=int(np.sum(b[:, 19] >= m.opt.iterations)),
        last_gradient_max=b[:, 20].max(),
        last_improvement_max=b[:, 21].max(),
        substep_collision=int((b[:, 7] > 0.01).any()),
        substep_extra_hit=int(((b[:, 7] > 0.01).any()) and not (f[:, 7] > 0.01).any()),
    )
    result["air_force_balance_N"] = abs(
        net.mean() - meta[k]["mass"] * (s[3280 * sub, 27] - s[2840 * sub, 27]) / 1.1
    )
    hit = np.flatnonzero(b[:, 30])
    if len(hit):
        result["unexpected_pair"] = "+".join(
            m.body(m.geom_bodyid[int(g) - 1]).name for g in b[hit[0], 30:32]
        )
    if group == "P0":
        with np.load(S / rows[uid]["trace"]) as orig:
            for key, v in z.items():
                if not np.array_equal(v, orig[key]):
                    raise ValueError((uid, key, np.max(abs(v - orig[key]))))
        assert [
            int(float(rows[uid][j]))
            for j in ("grasp_success", "lift_success", "transport_success")
        ] == [result[j] for j in Y[:3]]
        assert strict == int(float(review[uid]["controlled_place"]))
        result["exact_trace"] = 1

    return result


from freeze import read
import pandas as pd
split=read('SPLIT.csv').set_index('trial_id')
examples=set(split.query("example==1").index)
def task(job):
 uid,mode,g=job[:3]
 fresh=len(job)>3
 if fresh:
  k,p,est,c=job[3:]
 else:
  r=rows[uid];k=r['object_id'];p=np.array(json.loads(r['ground_truth_object_pose']));est=np.array(json.loads(r['estimated_object_pose']))
  c={n:json.loads(r[n]) for n in ['palm_relative_pose','approach_direction','pregrasp_distance','hand_pregrasp_6d','hand_close_6d']}
 rec=dict(trial_id=uid,object_id=k,mode=mode,group=g,split='pilot' if fresh else split.loc[uid,'split'])
 cmd,why=plan(model(k),est,c)
 if why:
  assert fresh
  return dict(rec,executed=0,failure_reason=why)
 Q,V,H=cmd
 m,idx=config(k,g)
 m=copy.copy(m)
 apply(m,mode,g)
 d,initial=init(m,p,Q[0])
 if not fresh:assert initial==r['initial_hash']
 ctrl=np.ascontiguousarray(np.c_[H,Q-V*m.actuator_biasprm[6:,2]/m.actuator_gainprm[6:,0]])
 sub=2 if g=='P1' else 1
 s=np.empty((5200*sub,43));b=np.zeros((5200*sub,32));a=np.zeros((m.ngeom,6));e=np.zeros((5200*sub,40))
 warning=native(m._address,d._address,idx.ctypes.data,sub,ctrl.ctypes.data,s.ctypes.data,b.ctypes.data,a.ctypes.data,e.ctypes.data)
 assert not warning and all(np.isfinite(w).all() for w in [s,b,e]) and abs(d.time-13)<1e-6
 out=statistics(k,'P0' if mode=='F0' and not fresh else 'new',m,s,b,a,sub,uid)
 t=slice(2840*sub,3280*sub);dt=m.opt.timestep;w=b[:3280*sub]
 tau=abs(e[:,:6]);lim=m.jnt_actfrcrange[m.actuator_trnid[:6,0],1]
 out.update(prox_s=(e[:,24]>.01).sum()*dt,prox_air_N=e[t,24].mean(),pad_air_N=b[t,12].mean(),palm_air_N=b[t,14].mean(),peak5=int(b[:,8].max()>5),long5=int(out['longest5_s']>=.1),high_N=int(out['through_Y2_longest_highforce_s']>=.05),max100_N=np.convolve(b[:,11],np.ones(40*sub)/(40*sub),'valid').max(),wrist=int(out['wrist_s']>0),selfhit=int(out['self_s']>0),self_pre=int(out['self_through_Y2_s']>0),wrist_pre=int(out['wrist_through_Y2_s']>0),tau_abs_max=tau.max(),tau_hold_avg=tau[t].mean(),sat_hold=((e[t,:6]>=lim-1e-7)).mean(),island_steps=e[:,29].sum(),ns_unfinished=e[:,30].sum(),newton_unfinished=e[:,31].sum(),ns_res95=np.percentile(e[:,32],95),deep_pre=int(out['through_Y2_longest5_s']>=.1 or out['through_Y2_longest3_s']>=.5),vel_pre=int(out['through_Y2_speed_max']>.8))
 for j in range(6):
  out['maxNm'+str(j)]=tau[:,j].max();out['holdNm'+str(j)]=e[t,j].mean()
 if (uid in examples and g=='P0') or (fresh and uid.endswith("_000_0")):
  np.savez_compressed("runs/"+uid+"_"+mode+("_"+g if fresh else "")+".npz",states=s,signal=b,ctrl=ctrl,extra=e)
 return dict(rec,executed=1,initial_hash=initial,control_hash=hashlib.sha256(ctrl.tobytes()).hexdigest(),**out)
def batch(name,jobs):
 dest=Path('runs/'+name+'.jsonl')
 if dest.exists():
  done={(r['trial_id'],r['mode'],r['group']) for r in map(json.loads,dest.read_text().splitlines())};jobs=[j for j in jobs if j[:3] not in done]
 if not jobs:return
 for k in meta:model(k)
 tm=perf_counter()
 with mp.Pool(int(os.getenv('WORKERS','13'))) as pool,dest.open('a') as out:
  for i,r in enumerate(pool.imap_unordered(task,jobs),1):
   print(json.dumps(r,allow_nan=False),file=out,flush=True)
   if i%20==0 or i==len(jobs):print(name,i,len(jobs),round(perf_counter()-tm,2),flush=True)
  pool.close();pool.join()
from fix import apply
if __name__=='__main__':
 mode,part=sys.argv[1:]
 batch('frozen',[(u,mode,g) for u in cases if part in ['all',split.loc[u,'split']] for g in (['P0','P1','P2','P4L','P4H'] if part=='all' and mode!='F0' else ['P0'])])
