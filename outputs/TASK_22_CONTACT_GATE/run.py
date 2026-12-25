from pathlib import Path
import collections,csv,copy,json,sys
from multiprocessing import Pool
import numpy as np
OUT=Path(__file__).resolve().parent
OLD=OUT.parent/'TASK_21_CMAP_REVO_BENCH'
HOT=OUT.parent/'TASK_21B_CMAP_HOTSPOT_REVO_BENCH'
load=lambda p:json.loads(p.read_text())
sys.path.insert(0,str(OUT.parent/'TASK_11A_REVO_BENCH'))
import run as b
mj=b.mj
METHODS=('geometry_original','geometry_bank','gate_geometry','gate_heat')
def check(m,est,c):
    target,R,_=b.pose_world(est,c)
    m.body_pos[m.body('fixture').id]=target
    m.body_quat[m.body('right_base_link').id]=b.ex.quat(R)
    d=mj.MjData(m);mj.mj_setConst(m,d)
    oq=int(m.joint('object_free').qposadr[0]);d.qpos[oq:oq+7]=est
    jids=[int(m.joint('right_'+s+'_joint').qposadr[0]) for s in b.CHANNELS]
    cls=b.classes(m)
    pre=np.array(c['hand_pregrasp_6d']);close=np.array(c['hand_close_6d'])
    worst={'self':0.,'table':0.,'object':0.,'palm':0.}
    opposition=None
    for frac in (0.,.25,.50,.75,1.):
        d.qpos[jids]=pre+(close-pre)*frac
        for i in range(m.neq):
            j,l=m.eq_obj1id[i],m.eq_obj2id[i]
            d.qpos[m.jnt_qposadr[j]]=np.polynomial.polynomial.polyval(d.qpos[m.jnt_qposadr[l]],m.eq_data[i,:5])
        mj.mj_fwdPosition(m,d)
        normals=collections.defaultdict(list)
        for cc in d.contact:
            x,y=map(int,cc.geom);a,z=int(cls[x]),int(cls[y])
            pen=max(0.,-float(cc.dist)*1000)
            if 1<=a<=6 and 1<=z<=6: worst['self']=max(worst['self'],pen)
            if a in range(1,7) and z==0 or z in range(1,7) and a==0: worst['table']=max(worst['table'],pen)
            if a==7 and 1<=z<=6 or z==7 and 1<=a<=6:
                finger=z if a==7 else a
                worst['object']=max(worst['object'],pen)
                if finger==1: worst['palm']=max(worst['palm'],pen)
                if cc.dist<=.0005 and finger>=2: normals[finger].append(np.array(cc.frame[:3])*(1 if a==7 else -1))
        if frac==1.:
            opposition=min((float(n@v) for n in normals[2] for f in (3,4,5,6) for v in normals[f]),default=None)
    flags=[k for k,v in worst.items() if v>{'self':.5,'table':.5,'object':5.,'palm':1.}[k]]
    if opposition is None or opposition>-.5: flags.append('no_opposed_normals')
    return dict(worst_penetration_mm=worst,opposition_cos=opposition,failed=flags)
def replay(job):
    k,j,name,c,e,t=job
    if c is None: return dict(object_id=k,scene=j,method=name,chosen='',raw_lift=0,credible_lift=0,place=0,flagged=0,reason='no_candidate')
    r,_=b.simulate(k,c['pose'],np.array(t),np.array(e),'bench')
    bad=bool(r.get('deep_any') or r.get('self_any'))
    return dict(object_id=k,scene=j,method=name,chosen=c['id'],raw_lift=int(r['Y2']),credible_lift=int(r['Y2'] and not bad),place=int(r['Y4'] and not bad),flagged=int(bad),reason=r['reason'])
def main():
    scenes=load(OLD/'SCENES.json'); old=load(OLD/'FROZEN.json')['bags'];hot=load(HOT/'FROZEN.json')['bags']
    jobs=[];protocol=[]
    for k in ('002','010'):
        b.ex.model(k);m=b.rig_model(k)
        bank=[]
        for name,g in (*old[k].items(),('hotspot',hot[k]['network'])):
            for i,c in enumerate(g['all']):
                id=f'{name}/{i}'
                if id in {u['id'] for u in bank}:continue
                bank.append(dict(c,id=id))
        assert len(bank)==15,[(a['id']) for a in bank]
        for s in [x for x in scenes if x['object_id']==k]:
            e,t=s['estimate'],s['truth']
            checks={u['id']:check(m,np.array(e),u['pose']) for u in bank}
            accepted=[u for u in bank if not checks[u['id']]['failed']]
            geo=lambda u:(u['rms_mm'],u['id'])
            # Use heat solely to break ordering among candidates passing identical physical checks.
            heat=lambda u:(-u['score_mean_percentile'],*geo(u))
            original=next(u for u in bank if u['id'].startswith('geometry/') and u['angle']==old[k]['geometry']['selected']['angle'])
            base=min(bank,key=geo)
            picks=[original,base,min(accepted,key=geo,default=None),min(accepted,key=heat,default=None)]
            for name,c in zip(METHODS,picks):
                jobs.append((k,s['scene'],name,c,e,t))
            protocol.append(dict(object_id=k,scene=s['scene'],checks=checks,choices={n:c['id'] if c else None for n,c in zip(METHODS,picks)}))
    (OUT/'SCREEN.json').write_text(json.dumps(protocol,indent=2))
    unique={}
    for k,j,name,c,e,t in jobs:
        key=(k,j,json.dumps(c['pose'],sort_keys=True) if c else None)
        unique.setdefault(key,(k,j,name,c,e,t))
    print(f'{len(jobs)} scored rows; {len(unique)} unique replays, including no-candidate entries',flush=True)
    with Pool(6) as pool: res=dict(zip(unique,pool.map(replay,unique.values())))
    rows=[]
    for k,j,name,c,e,t in jobs:
        key=(k,j,json.dumps(c['pose'],sort_keys=True) if c else None)
        rows.append(dict(res[key],method=name,chosen=c['id'] if c else ''))
    b.write(OUT/'PAIRED.csv',rows)
    ref={(r['object_id'],int(r['scene'])):r for r in csv.DictReader((OLD/'PAIRED.csv').open()) if r['method']=='geometry'}
    for r in rows:
        if r['method']=='geometry_original':
            assert all(r[x]==int(ref[r['object_id'],r['scene']][x]) for x in ('raw_lift','credible_lift','place')),r
    for k in ('all','002','010'):
        for name in METHODS:
            rr=[r for r in rows if (k=='all' or k==r['object_id']) and r['method']==name]
            print(k,name,len(rr),[sum(r[a] for r in rr) for a in ('raw_lift','credible_lift','place','flagged')],dict(collections.Counter(r['reason'] for r in rr)),flush=True)
if __name__=='__main__':main()
