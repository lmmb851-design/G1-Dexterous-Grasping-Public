import pathlib,json,csv,sys,runpy,hashlib
from multiprocessing import Pool
import numpy as np,trimesh
import geometry
D=pathlib.Path(__file__).resolve().parent;P=D.parent
R=P/'G1_FORMAL_R01/R01_FINAL_TEST'
O=D/sys.argv[1]; O.mkdir(exist_ok=False)
cfg=json.loads((D/'PROTOCOL.json').read_text()); key=O.name;vals=cfg['objects'][key]; dims=np.array(vals['dims']); shape=vals['shape']; mass=vals['mass']
g=runpy.run_path(str(R/'simulate.py'))['init_final'].__globals__
g['k']='036'
g['init_final']('036',O)
b=g['b'];w=g['w'];ns=g['ns'];original=g['original']
# Construct unknown geometry for the simulator, never pass this data to decide().
if shape=='scan':
 mesh=trimesh.load(D/'meshes'/f'{key}.stl')
elif shape=='flat':
 mesh=trimesh.creation.cylinder(radius=dims[0]/2,height=dims[2],sections=48)
elif shape=='block':
 mesh=trimesh.creation.box(extents=dims)
else:
 mesh=trimesh.creation.icosphere(subdivisions=3,radius=1); mesh.vertices*=dims/2
 if shape=='tapered':
  mesh.vertices[:,:2]*=(1-.15*mesh.vertices[:,2:]/(dims[2]/2))
mesh.export(O/'surface.stl')
def build(k):
 tree=original('036'); rt=tree.getroot(); target=rt.find(".//body[@name='target']")
 target.set('pos', b.ex.world.vec([.315,-.27,b.ex.table_z+dims[2]/2+.0002]) if hasattr(b.ex,'world') and hasattr(b.ex.world,'vec') else ' '.join(map(str,[.315,-.27,b.ex.table_z+dims[2]/2+.0002])))
 inert=target.find('inertial');inert.attrib.pop('fullinertia',None);inert.set('diaginertia',' '.join(map(str,mass*np.array([dims[1]**2+dims[2]**2,dims[0]**2+dims[2]**2,dims[0]**2+dims[1]**2])/12)))
 inert.set('mass',str(mass));inert.set('pos','0 0 0')
 asset=rt.find('asset')
 scan=asset.find("mesh[@name='scan']");scan.set('file',str(O/'surface.stl'))
 if shape=='flat': kwargs={'type':'cylinder','size':f'{dims[0]/2} {dims[2]/2}'}
 elif shape=='block':kwargs={'type':'box','size':' '.join(map(str,dims/2))}
 elif shape=='scan':
  b.ET.SubElement(asset,'mesh',name='scan_collision',file=str(D/'meshes'/f'{key}_hull.stl'))
  kwargs={'type':'mesh','mesh':'scan_collision'}
 elif shape=='tapered':kwargs={'type':'mesh','mesh':'scan'}
 else:kwargs={'type':'ellipsoid','size':' '.join(map(str,dims/2))}
 proxy=target.find("geom[@name='proxy0']")
 proxy.attrib.pop('size',None);proxy.attrib.pop('mesh',None);proxy.attrib.update(kwargs)
 return tree
def model(k):return b.mj.MjModel.from_xml_string(b.ET.tostring(build(k).getroot(),encoding='unicode'))
b.ex.meta['036']=dict(b.ex.meta['036'],dims=dims.tolist(),mass=mass);g['original']=build;b.build_xml=build;b.ex.model=model;w.base=model('036')
def clear(k,q):
 n=b.ex.R.from_quat(q[:,[4,5,6,3]]).as_matrix()[:,2,:]
 if shape=='flat':d=abs(n[:,2])*dims[2]/2+np.linalg.norm(n[:,:2],axis=1)*dims[0]/2
 elif shape=='block':d=np.abs(n)@(dims/2)
 elif shape in ('tapered','scan'):d=np.concatenate([(-x@mesh.vertices.T).max(1) for x in np.array_split(n,12)])
 else:d=np.linalg.norm(n*dims/2,axis=1)
 return (q[:,2]-b.ex.table_z-d)*1000
b.ex.clearance=clear
import ast
dep=P/'G1_repro_20261219/outputs/TASK_32_RGBD_POSE_PAIR/run.py'
src=dep.read_text()
fn=next(x for x in ast.parse(src).body if isinstance(x,ast.FunctionDef) and x.name=='depth_points')
code=ast.get_source_segment(src,fn)
assert "z<b.ex.meta[k]['dims'][2]+.020" in code
exec(compile(code.replace("z<b.ex.meta[k]['dims'][2]+.020","z<.120"),str(dep),'exec'),g)

sc=vals['scenes']; bank=cfg['bank']; scenes=[]; jobs=[]
for r in sc:
 name=r['id']
 # For an ellipsoid/block use known simulation truth only to construct the scene.
 pose=[r['x'],r['y'],b.ex.table_z+dims[2]/2+.0002,*b.ex.quat(b.ex.rot(r['yaw']))]
 s={'id':name,'band':r['band'],'pose':pose}
 try:
  points=g['depth_points'](np.asarray(pose),name);routing=geometry.decide(points,b.ex.table_z,bank);e=routing['pose']
 except (ValueError,RuntimeError):routing=None;e=None
 baseline=g['diversify'](routing['baseline'] if routing else dict(bank['gentle_close']))
 if routing and routing['family']!='fallback':
  replacement=dict(angle=99,family=routing['family'],staged=False,c=routing['candidate'])
  expanded=[replacement if x['family']=='lighter_close' else x for x in baseline]; members=baseline+[replacement]
 else: expanded=baseline;members=baseline
 scenes.append(dict(scene=s,decision=routing,old=[x['family'] for x in baseline],expanded=[x['family'] for x in expanded]))
 jobs.extend((s,e,v,'depth_only_transfer') for v in members)
(O/'SCENES.json').write_text(json.dumps(scenes,indent=2))
def run(job):
 return {'pitch':'','distance_m':'',**g['worker'](job),'object_id':key}
with Pool(2) as pool,(O/'RESULTS.csv').open('w',newline='') as f:
 w=None
 for i,r in enumerate(pool.imap(run,jobs),1):
  if w is None:w=csv.DictWriter(f,list(r));w.writeheader()
  w.writerow(r);f.flush()
  if i%12==0:print(i,len(jobs),flush=True)
assert i==len(jobs)
