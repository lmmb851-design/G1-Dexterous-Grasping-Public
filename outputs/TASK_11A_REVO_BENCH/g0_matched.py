"""Frozen G0 C-LR choices on the same Oracle-centered scenes and action."""
from run import *

def job(args):
    k,j,c,mode=args
    est=p.sc[k,str(j)][0].copy()
    rng=np.random.default_rng(11200+int(k)*10+j)
    offset=rng.uniform(-.003,.003,2);yaw=float(rng.uniform(-3,3))
    truth=est.copy();truth[:2]+=offset;truth[3:]=ex.quat(ex.rot(yaw)@ex.mat(truth[3:]))
    result,_=simulate(k,c,truth,est,mode)
    return dict(object_id=k,scene=j,mode=mode,seed=11200+int(k)*10+j,
                offset_x_mm=offset[0]*1000,offset_y_mm=offset[1]*1000,yaw_error_deg=yaw,
                nominal_pose=json.dumps(est.tolist()),true_pose=json.dumps(truth.tolist()),
                candidate=c['source'],reference=json.dumps(c),**result)

def main():
    choices={(r['object_id'],r['scene']):r['choice'] for r in p.choices if r['method']=='C-LR'}
    jobs=[]
    for k in sorted(ex.meta):
        rig_model(k);ex.model(k)
        for j in range(10):
            cid=choices[k,str(j)]
            truth,estimate=p.sc[k,str(j)]
            c=copy.deepcopy(p.cand[cid])
            # Preserve G0 orientation, relative offset and hand controls.
            # Remove observation-center error by translating to Oracle center,
            # then represent the same world orientation in the true object frame.
            O=ex.mat(truth[3:]);E=ex.mat(estimate[3:])
            q=np.array(c['palm_relative_pose'])
            c['palm_relative_pose']=[*(O.T@E@q[:3]),*ex.quat(O.T@E@ex.mat(q[3:]))]
            c['approach_direction']=(O.T@E@np.array(c['approach_direction'])).tolist()
            c['source']=cid
            jobs.extend([(k,j,c,'bench'),(k,j,c,'G1')])
    results=[]
    with Pool(8) as workers:
        for n,r in enumerate(workers.imap_unordered(job,jobs,chunksize=1),1):
            results.append(r)
            if n%20==0:print('matched G0',n,len(jobs),flush=True)
    write(OUT/'G0_MATCHED.csv',results)
if __name__=='__main__':main()
