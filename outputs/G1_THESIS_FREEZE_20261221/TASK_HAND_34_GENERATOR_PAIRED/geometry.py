"""The geometry router has no object ID, mesh, pose, RGB, labels, or trial outcome as inputs."""
import copy
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

def decide(points, table_z, bank):
 p=np.asarray(points,float); assert p.ndim==2 and p.shape[1]==3 and len(p)>=120
 a=np.quantile(p[:,:2],.01,axis=0)
 b=np.quantile(p[:,:2],.99,axis=0)
 h=float(np.quantile(p[:,2],.995)-table_z)
 w=float(np.max(b-a)); narrow=float(np.min(b-a))
 center=(a+b)/2
 if h/max(w,1e-6)<.55 and narrow/max(w,1e-6)>.68:
  family='oblique_staged'
  hull=p[ConvexHull(p[:,:2]).vertices,:2]
  rad=w/2
  fit=least_squares(lambda t:np.r_[np.linalg.norm(hull-t[:2],axis=1)-t[2],.7*(t[:2]-center),1.2*(t[2]-rad)],np.r_[center,rad],bounds=(np.r_[center-.018,rad*.76],np.r_[center+.018,rad*1.35]),loss='soft_l1',f_scale=.002)
  center=fit.x[:2]; w=2*fit.x[2]
 elif .72<=h/max(w,1e-6)<=1.25 and narrow/max(w,1e-6)>.68 and w<=.055:
  family='three_finger'
 elif .62<=h/max(w,1e-6)<=1.25 and narrow/max(w,1e-6)>.68 and w<=.076:
  family='gentle_close'
 else:family='fallback'
 # Fixed nominal geometry; no asset-dependent scaling of joints or identity lookup.
 p0=copy.deepcopy(bank['gentle_close']); p0['hand_close_6d']=copy.deepcopy(bank['full_close'])
 p0['palm_relative_pose'][0]-=.40*(w-.060)
 plan=copy.deepcopy(p0 if family=='fallback' else bank[family])
 nominal={'three_finger':.052,'gentle_close':.060,'oblique_staged':.085,'fallback':w}[family]
 base=np.array(plan['palm_relative_pose'])
 base[0]-=.40*(w-nominal)
 plan['palm_relative_pose']=base.tolist()
 # Only allow the calibrated table height and depth-derived object center.
 e=np.r_[center,table_z+h/2,1.,0,0,0.]
 return dict(family=family,pose=e.tolist(),baseline=p0,candidate=plan,height_m=h,width_m=w,narrow_m=narrow,stage=(family=='oblique_staged'))
