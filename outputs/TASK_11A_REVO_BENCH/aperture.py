"""Measure an unloaded, self-collision-free opening proxy from the exact rig."""
from run import *

def main():
    m=copy.copy(rig_model('002'))
    m.body_pos[m.body('fixture').id]=[0,0,1.4]
    d=mj.MjData(m);mj.mj_setConst(m,d)
    cls=classes(m)
    hand=[]
    for c in CHANNELS:hand.append(m.joint('right_'+c+'_joint').qposadr[0])
    thumb=m.geom('revo_right_thumb_touch_link_col').id
    index=m.geom('revo_right_index_touch_link_col').id
    rows=[]
    for flex in np.linspace(0,.4,5):
        for aux in np.linspace(0,1.57,33):
            d.qpos[hand]=[flex,aux,0,0,0,0]
            for i in range(m.neq):
                j,k=m.eq_obj1id[i],m.eq_obj2id[i]
                d.qpos[m.jnt_qposadr[j]]=np.polynomial.polynomial.polyval(d.qpos[m.jnt_qposadr[k]],m.eq_data[i,:5])
            mj.mj_fwdPosition(m,d)
            if any(c.dist<-.0001 and 1<=cls[c.geom[0]]<=6 and 1<=cls[c.geom[1]]<=6 for c in d.contact):continue
            # Actual mesh-surface gap; center distance is an upper proxy, not graspable diameter.
            surface=mj.mj_geomDistance(m,d,thumb,index,.3,np.zeros(6))
            center=np.linalg.norm(d.geom_xpos[thumb]-d.geom_xpos[index])
            rows.append(dict(flex_rad=flex,aux_rad=aux,surface_gap_mm=surface*1000,pad_center_distance_mm=center*1000))
    write(OUT/'APERTURE.csv',rows)
    print('valid unloaded configurations',len(rows),'max touch mesh gap',max(r['surface_gap_mm'] for r in rows),
          'max center distance',max(r['pad_center_distance_mm'] for r in rows))
if __name__=='__main__':main()
