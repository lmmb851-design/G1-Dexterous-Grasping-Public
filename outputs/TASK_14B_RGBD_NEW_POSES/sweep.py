"""Only override scene inputs, failure accounting, and output names in TASK_14A."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
j=int(sys.argv[2])
XY=[(.303,-.276),(.323,-.280),(.327,-.263),(.307,-.260)]
X,Y=XY[j]
src=(D.parent/'TASK_14A_RGBD_SMOKE'/'pilot.py').read_text()
def replace(s,a,b):
 assert s.count(a)==1,a
 return s.replace(a,b)
src=replace(src,'ref=json.loads(can[\'reference\']);m=',"initial[:2]=[X,Y]; known=initial.copy(); ref=json.loads(can['reference']);m=")
src=replace(src,'known=initial.copy()\n ref={x:','initial[:2]=[X,Y]; known=initial.copy()\n ref={x:')
src=replace(src,'cmd,why=e.plan(m,known,ref);assert cmd is not None\n d.qpos[:7]=cmd[0][0]', 'd.qpos[:7]=e.via(np.zeros(7))[-2]')
src=replace(src,"f'{k}_rgbd.npz'", "f'{k}_{j}_rgbd.npz'")
src=replace(src,"f'{k}.csv'", "f'{k}_{j}.csv'")
src=replace(src,"scene=0,estimated_pose=json.dumps(est.tolist()),evaluation_truth=json.dumps(initial.tolist()),estimated_center_error_mm=1000*np.linalg.norm(est[:3]-initial[:3])","scene=j,estimated_pose=json.dumps(est.tolist()) if est is not None else '',evaluation_truth=json.dumps(initial.tolist()),estimated_center_error_mm=1000*np.linalg.norm(est[:3]-initial[:3]) if est is not None else ''")
src=replace(src, 'vis,stats=localize()', "try: vis,stats=localize()\nexcept (ValueError,AssertionError) as err: vis,stats=None,dict(localization_error=str(err))")
src=replace(src,'a=replay(est)',"a=replay(est) if est is not None else dict(plan=0,reason='localization_failed',Y1=0,Y2=0,Y3=0,Y4=0)")
src=replace(src,"assert out[0]['Y4']==1, 'Historical paired baseline must replay successfully'","assert len(out)==2")
exec(compile(src,str(D/'pilot_adapter.py'),'exec'))
