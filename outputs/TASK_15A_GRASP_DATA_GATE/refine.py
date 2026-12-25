import sys
from pathlib import Path
D=Path(__file__).resolve().parent
K=sys.argv[1]
src=(D/'collect.py').read_text()
start,end=src.index('design=dict('),src.index('def read(')
if K=='002':
 mapping=dict(in24=(0,24,0,0),out24=(0,-24,0,0),low22=(-22,-10,0,0),wide=(0,-5,0,-.40),wide2=(0,0,0,-.60))
else:
 mapping=dict(base=(0,0,0,0),in8=(0,8,0,0),out8=(0,-8,0,0),high12=(12,0,0,0),relax=(0,0,0,-.18))
src=src[:start]+'design='+repr(mapping)+'\n'+src[end:]
src=src.replace("D/f'{K}.csv'","D/f'{K}_refine.csv'")
src=src.replace("if name=='base':","if name=='base' and False:")
if K=='013':
    src=src.replace("q=D.parent/'TASK_01_FEASIBILITY'","q=D.parent/'TASK_03_LEARNING_PILOT'")
    src=src.replace("import execute as e","import execute as e\n import experiment as x")
    a=src.index('  cmd,why=e.plan')
    z=src.index(" if not out.get",a)
    src=src[:a]+"""  g=x.task((f'pilot15_{j}_{name}','F1','P0',K,truth,est,c))
  out={f:g.get(f,'') for f in ('executed','Y1','Y2','Y3','Y4','deep_pre','self_pre')}
  out.update(planning_pass=int(bool(g['executed'])),reason=g.get('failure_reason','ok'))
"""+src[z:]
exec(compile(src,str(D/'refine_runtime.py'),'exec'))
