import json,numpy as np
from pathlib import Path
P=json.loads(Path('protocol.json').read_text())
def order(obs,seed):
    if seed is not None:
        return np.random.Generator(np.random.PCG64(seed)).permutation(P['angles']).tolist(),[]
    center=np.array([obs['x'],obs['y'],obs['center_z']])
    to_target=center-[0,0,.793]
    to_target/=np.linalg.norm(to_target)
    # Rays cast from the estimated sidewall toward the pre-grasp side.
    # Static scene AABBs: tabletop from scene.xml, conservative central torso proxy.
    boxlo=np.array([[.20,-.48,.796],[-.12,-.12,.79]])
    boxhi=np.array([[.67,.22,.84],[.12,.12,1.19]])
    result=[]
    for angle in P['angles']:
        a=np.deg2rad(angle);d=np.array([np.cos(a),np.sin(a),0.])
        origin=center-.5*obs['diameter']*d
        tang=np.array([-d[1],d[0],0])
        rays=[-d]
        for theta in np.deg2rad([P['cone_deg']/2,P['cone_deg']]):
            for phi in np.arange(24)*np.pi/12:
                rays.append(-np.cos(theta)*d+np.sin(theta)*(np.cos(phi)*tang+[0,0,np.sin(phi)]))
        rays=np.array(rays)[:,None,:]
        rays=np.where(abs(rays)<1e-12,1e-12,rays)
        u,v=(boxlo-origin)/rays,(boxhi-origin)/rays
        near=np.maximum(0,np.minimum(u,v).max(2))
        far=np.maximum(u,v).min(2)
        gap=min(P['cap_m'],np.where(far>=near,near,np.inf).min())
        direction=float(to_target@d)
        val=P['approach_weight']*direction+P['clearance_weight']*gap/P['cap_m']
        result.append(dict(angle=angle,direction=direction,clearance_m=gap,score=val))
    result.sort(key=lambda v:(-v['score'],v['angle']))
    return [r['angle'] for r in result],result
