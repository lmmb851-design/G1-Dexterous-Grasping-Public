"""Point-cloud-only opposing-contact proposal with a frozen Revo swept-pad model."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import mujoco as mj

DIGITS=('thumb','index','middle','ring','pinky')
ANGLE_SECTORS=np.array([[60,65,70],[72,77,82],[84,88,92],[94,98,102],[104,108,112]])
PAD_STEPS=11
CONTACT_TOL=.003
OPEN_TOL=.004
TABLE_CLEARANCE=.003


def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)


def estimate_shape(cloud, center, camera, table_z):
    """Visible normals and a reflected support polytope; no object mesh access."""
    points=np.asarray(cloud,dtype=float)
    neighbors=cKDTree(points).query(points,k=20)[1]
    neighborhoods=points[neighbors]
    centered=neighborhoods-neighborhoods.mean(axis=1,keepdims=True)
    covariance=np.einsum('nki,nkj->nij',centered,centered)/20
    _,vectors=np.linalg.eigh(covariance)
    normals=vectors[:,:,0]
    normals*=np.where(np.sum(normals*(camera-center-points),axis=1)>=0,1,-1)[:,None]
    _,axes=np.linalg.eigh(np.cov(points[:,:2].T))
    major=axes[:,-1]
    major_angle=np.arctan2(major[1],major[0])
    # Central reflection only in table plane; z profile stays observed.
    reflected=points.copy();reflected[:,:2]*=-1
    completed=np.vstack([points,reflected])
    # Fixed bounded set of support directions; include the observed PCA axes.
    angles=major_angle+np.arange(16)*np.pi/8
    flat=np.c_[np.cos(angles),np.sin(angles),np.zeros(16)]
    directions=[flat,np.array([[0,0,1],[0,0,-1]])]
    for z in (-.5,.5):
        directions.append(np.c_[flat[::2,:2]*np.sqrt(1-z*z),np.full(8,z)])
    directions=np.vstack(directions)
    caps=np.quantile(completed@directions.T,.995,axis=0)+.001
    # Table is known; the object is assumed upright and supported by it.
    caps[17]=center[2]-table_z
    return dict(points=points,normals=normals,completed=completed,
                planes=directions,caps=caps,major=major,
                extent=np.ptp(points,axis=0),height=points[:,2].max()+center[2]-table_z)


class Hand:
    """Hand-only FK from the frozen robot template and its five joint equalities."""
    def __init__(self,template,hand):
        self.m=mj.MjModel.from_xml_path(str(template))
        self.d=mj.MjData(self.m)
        self.hand=hand
        self.palm=self.m.body('right_base_link').id
        self.camera=self.m.cam('head_rgbd').id
        self.active=self.m.jnt_qposadr[self.m.actuator_trnid[:6,0]]
        self.pad_ids=[self.m.geom(f'revo_right_{d}_touch_link_col').id for d in DIGITS]
        self.geom_ids=[i for i in range(self.m.ngeom) if self.m.geom(i).name.startswith('revo_right_') or
                       (self.m.body(self.m.geom_bodyid[i]).name.startswith('right_wrist_') and self.m.geom_contype[i])]
        assert self.m.neq==5
        self.samples={}
        for i in self.geom_ids:
            g=self.m.geom(i)
            if int(self.m.geom_type[i])==int(mj.mjtGeom.mjGEOM_MESH):
                mid=int(self.m.geom_dataid[i]); start=self.m.mesh_vertadr[mid]
                v=self.m.mesh_vert[start:start+self.m.mesh_vertnum[mid]]
                ids=np.r_[np.argmin(v,axis=0),np.argmax(v,axis=0)]
                # Fixed six mesh extrema and centroid; pad coverage approximated.
                self.samples[i]= np.vstack([v[ids],v.mean(axis=0)])
            else:
                size=self.m.geom_size[i]
                self.samples[i]=np.vstack([np.diag(size),-np.diag(size),np.zeros(3)])
        mj.mj_forward(self.m,self.d)
        self.camera_position=self.d.cam_xpos[self.camera].copy()
        self.base=Rotation.from_quat(np.roll(hand['T_object_palm_nominal_before_gravity_settle']['WXYZ'],-1)).as_matrix()

    def fk(self,q):
        self.d.qpos[self.active]=q
        for i in range(self.m.neq):
            j,k=self.m.eq_obj1id[i],self.m.eq_obj2id[i]
            x=self.d.qpos[self.m.jnt_qposadr[k]]
            self.d.qpos[self.m.jnt_qposadr[j]]=np.polynomial.polynomial.polyval(x,self.m.eq_data[i,:5])
        mj.mj_kinematics(self.m,self.d)
        p=self.d.xpos[self.palm]
        r=self.d.xmat[self.palm].reshape(3,3)
        def sample(i):
            points=self.samples[i]@self.d.geom_xmat[i].reshape(3,3).T+self.d.geom_xpos[i]
            return (points-p)@r
        return np.array([sample(i) for i in self.pad_ids]),np.concatenate([sample(i) for i in self.geom_ids])

    def sweep(self,pre,close,r):
        t=np.linspace(0,3.2,PAD_STEPS)
        rate=np.array(self.hand['close']['slew_rate_rad_s'])*2.2
        pads=[]; clearance=[]
        for time in t:
            q=pre+np.minimum(time*rate,close-pre)
            pad,all_points=self.fk(q)
            pads.append(pad@r.T);clearance.append(all_points@r.T)
        return np.array(pads),np.array(clearance)


def choose_angles(shape, hand):
    """One angle from each fixed reachable side-approach sector."""
    normals=shape['normals']
    side=normals[np.abs(normals[:,2])<.65]
    if not len(side):side=normals
    p0,_=hand.fk(np.array(hand.hand['preshape']['target_rad']))
    axis=p0[1:,:, :].mean(axis=(0,1))-p0[0].mean(axis=0)
    choices=[]
    for sector in ANGLE_SECTORS:
        scores=[]
        for angle in sector:
            r=Rotation.from_euler('z',angle,degrees=True).as_matrix()@hand.base
            n=r@axis;n[2]=0;n=unit(n)
            # A visible side normal parallel to closing axis supports an
            # opposing mirrored side; PCA direction is a secondary tie-break.
            support=np.mean(np.abs(side@n))
            pca=max(abs(n[:2]@shape['major']),abs(n[:2]@np.array([-shape['major'][1],shape['major'][0]])))
            scores.append(support+.05*pca)
        choices.append(int(sector[int(np.argmax(scores))]))
    return choices


def propose(shape,hand,center,table_z,base,angle,variant):
    """Fixed 27-position search per slot. No IK or physics-based labels."""
    R=Rotation.from_euler('z',angle,degrees=True).as_matrix()
    palm_r=R@hand.base
    pre=np.array(base['hand_pregrasp_6d'])
    close=np.array(base['hand_close_6d'])
    pads,body=hand.sweep(pre,close,palm_r)
    planes=shape['planes'];caps=shape['caps']
    # The actual maximum open projected pad separation must admit object width.
    thumb=pads[0,0].mean(axis=0);fingers=pads[0,1:].mean(axis=(0,1))
    span_axis=fingers-thumb;span_axis[2]=0;span_axis=unit(span_axis)
    aperture=max((pads[0,1:]@span_axis).max()-(pads[0,0]@span_axis).min(),0)
    width=np.ptp(shape['completed']@span_axis)
    info=dict(approach_angle_deg=angle,variant=variant,open_aperture_mm=aperture*1000,
              estimated_width_mm=width*1000,observed_extent_mm=(shape['extent']*1000).tolist(),
              estimated_height_mm=shape['height']*1000)
    if width>aperture+.004:
        return None,dict(info,geometry_reject='width_exceeds_open_aperture')
    # Match the swept thumb and middle pad midpoint to the estimated object
    # body. The four variants change depth and height, with a local 3x3x3 grid.
    t=PAD_STEPS//2
    anchor=(pads[t,0].mean(axis=0)+pads[t,2].mean(axis=0))/2
    ext=anchor.copy();ext[2]=0;ext=unit(ext)
    lat=np.array([-ext[1],ext[0],0])
    z_floor=table_z-center[2]-body[:,:,2].min()+TABLE_CLEARANCE
    band=variant//2
    base_z=max(-anchor[2]+shape['height']*(.08+.20*band),z_floor+band*.008)
    depth=(-.008,.008)[variant%2]
    base_p=-anchor.copy();base_p[2]=base_z;base_p+=depth*ext
    translations=np.array([base_p+dx*ext+dy*lat+[0,0,dz]
                           for dx in (-.005,0,.005) for dy in (-.008,0,.008) for dz in (0,.006,.012)])
    # Signed support-plane distance is only an approximation; positive outside.
    projections=pads@planes.T
    shift=translations@planes.T-caps
    value=projections[None,...]+shift[:,None,None,None,:]
    distances=value.max(axis=-1)
    hit_dist=distances.min(axis=-1)
    near=hit_dist<=CONTACT_TOL
    first=np.argmax(near,axis=1)
    reached=near.any(axis=1)
    open_dist=(body[0]@planes.T)[None,:,:]+shift[:,None,:]
    open_pen=open_dist.max(axis=-1).min(axis=-1)
    open_ok=open_pen>=-OPEN_TOL
    # Palm/hand/wrist table margin evaluated over unloaded closure sweep.
    table_ok=(translations[:,2]+center[2]+body[:,:,2].min())>=table_z+TABLE_CLEARANCE-1e-9
    info.update(grid_n=len(translations),open_clear_n=int(open_ok.sum()),table_clear_n=int(table_ok.sum()),
                thumb_reach_n=int(reached[:,0].sum()),any_other_reach_n=int(reached[:,1:].any(axis=1).sum()),
                open_table_thumb_n=int((open_ok&table_ok&reached[:,0]).sum()),
                open_table_both_reach_n=int((open_ok&table_ok&reached[:,0]&reached[:,1:].any(axis=1)).sum()))
    scored=[]
    for i in range(len(translations)):
        if not (open_ok[i] and table_ok[i] and reached[i,0]):
            continue
        normals=[];positions=[]
        for digit in range(5):
            frame=first[i,digit]
            vertex=int(np.argmin(distances[i,frame,digit]))
            face=int(np.argmax(value[i,frame,digit,vertex]))
            normals.append(planes[face])
            positions.append(pads[frame,digit,vertex]+translations[i])
        normals=np.array(normals);positions=np.array(positions)
        cosine=normals[1:]@normals[0]
        opposing=reached[i,1:]&(cosine<-.3)
        n=int(opposing.sum())
        if n==0:continue
        # Favor genuinely opposed side faces and multiple fingers; penalize
        # substantial gaps, high vertical normal components and open overlap.
        ncos=-cosine[opposing].mean()
        side=1-(abs(normals[0,2])+abs(normals[1:][opposing,2]).mean())/2
        score=4*n+ncos+side+.15*reached[i,1:].sum()+min(open_pen[i],.010)*20
        scored.append((score,i,n,ncos,positions))
    info['opposing_grid_n']=len(scored)
    if not scored:
        return None,dict(info,geometry_reject='no_swept_opposing_contact_pair')
    score,i,n,ncos,positions=max(scored,key=lambda v:(v[0],-v[1]))
    palm=translations[i]
    candidate=dict(palm_relative_pose=[*palm,*np.roll(Rotation.from_matrix(palm_r).as_quat(),1)],
                   approach_direction=R[:,0].tolist(),pregrasp_distance=base['pregrasp_distance'],
                   hand_pregrasp_6d=pre.tolist(),hand_close_6d=close.tolist(),angle=float(angle))
    return candidate,dict(info,geometry_reject='',predicted_opposing_fingers=n,predicted_opposition_cosine=-ncos,
                          geometry_score=score,open_margin_mm=open_pen[i]*1000,
                          predicted_contact_xyz_m=positions.tolist(),search_grid_n=27)
