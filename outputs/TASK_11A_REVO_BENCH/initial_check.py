"""Check frozen bench pre-grasp configurations for initial negative contact distances."""
from run import *

def main():
    best=json.load(open(OUT/'BEST.json'))
    records=[]
    for r in read(OUT/'REPEAT.csv'):
        if r['mode']!='bench':continue
        k=r['object_id'];c=best[k]['parameters'];truth=np.array(json.loads(r['true_pose']));est=np.array(json.loads(r['nominal_pose']))
        pos,rot,v=pose_world(est,c)
        m=copy.copy(rig_model(k));m.body_pos[m.body('fixture').id]=pos-v;m.body_quat[m.body('right_base_link').id]=ex.quat(rot)
        d=mj.MjData(m);mj.mj_setConst(m,d);oq=m.joint('object_free').qposadr[0];d.qpos[oq:oq+7]=truth;mj.mj_forward(m,d)
        cls=classes(m)
        dist=[float(x.dist) for x in d.contact if 1<=cls[x.geom[0]]<=6 or 1<=cls[x.geom[1]]<=6]
        records.append(dict(object_id=k,scene=r['scene'],min_hand_contact_distance_mm=min(dist)*1000 if dist else '',
                            any_initial_negative_contact=int(any(a<0 for a in dist)),n_hand_contacts=len(dist)))
    write(OUT/'INITIAL_CHECK.csv',records)
    print('initial negative hand contacts',sum(r['any_initial_negative_contact'] for r in records),'of',len(records))

if __name__=='__main__':main()
