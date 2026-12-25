from pathlib import Path
import csv,importlib.util,json
import numpy as np
D=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('waist25',D.parent/'TASK_25_WAIST_STATIC_GATE/run.py')
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
k='002'
def make():
 tree=b.build_xml(k);root=tree.getroot();body=root.find(".//body[@name='torso_link']")
 b.ET.SubElement(body,'joint',name='tested_waist_pitch',type='hinge',axis='0 1 0',range='-.52 .52',damping='1',armature='.05')
 b.ET.SubElement(root.find('actuator'),'position',name='test_pitch_servo',joint='tested_waist_pitch',kp='700',kv='50',ctrlrange='-.52 .52',forcerange='-35 35')
 m=b.mj.MjModel.from_xml_string(b.ET.tostring(root,encoding='unicode'))
 b.ex.apply(m,'F1','P0')
 assert m.nu==14 and m.nmocap==0,m.nu
 return m
def collect(m,d,ctrl,cls,oq,ov):
 n=len(ctrl);s=np.zeros((n,25));ss=np.zeros((n,20));pad=np.zeros((n,5,4));snap=np.zeros(m.nq+m.nv);qlog=[]
 for i in range(0,n,8):
  j=min(n,i+8)
  err=b.native(m._address,d._address,j-i,cls.ctypes.data,m.body('right_base_link').id,m.body('target').id,oq,ov,
      ctrl[i:j].ctypes.data,s[i:j].ctypes.data,ss[i:j].ctypes.data,pad[i:j].ctypes.data,-1,snap.ctypes.data)
  if err:raise RuntimeError(err)
  qlog.append((d.time,float(np.rad2deg(d.qpos[waist]))))
 return s,ss,pad,qlog
def trial(scene,e,cmd,mode):
 m=make();d=b.mj.MjData(m);cls=b.classes(m)
 oq=int(m.joint('object_free').qposadr[0]);ov=int(m.joint('object_free').dofadr[0])
 global waist
 waist=int(m.joint('tested_waist_pitch').qposadr[0])
 arm=[int(m.jnt_qposadr[j]) for j in m.actuator_trnid[6:13,0]]
 start=cmd[0];goal=np.deg2rad(20)
 d.qpos[arm]=start;d.qpos[oq:oq+7]=e
 d.qpos[waist]=0 if mode=='from_upright' else goal
 d.ctrl[6:13]=start;d.ctrl[-1]=d.qpos[waist]
 b.mj.mj_forward(m,d)
 t=np.arange(0,2.5,b.DT)
 ramp=b.sm(t/1.8)*goal if mode=='from_upright' else np.full(len(t),goal)
 u=ramp+np.gradient(ramp,b.DT)*50/700
 pre=np.ascontiguousarray(np.c_[np.zeros((len(t),6)),np.tile(start,(len(t),1)),u])
 s,signals,pads,q1=collect(m,d,pre,cls,oq,ov)
 prehit=bool((signals[:,1:8]>.01).any())
 moved=float(np.linalg.norm(s[:,:3]-e[:3],axis=1).max()*1000)
 settle_angle=float(np.rad2deg(d.qpos[waist]))
 assert not d.xfrc_applied.any() and not d.qfrc_applied.any()
 path=np.ascontiguousarray(np.c_[b.hand_commands(c),cmd,np.full(b.N,goal)])
 trace,signal,pads,q2=collect(m,d,path,cls,oq,ov)
 assert not d.xfrc_applied.any() and not d.qfrc_applied.any()
 target,R,v=b.pose_world(e,c)
 r=b.evaluate(k,trace,signal,pads,e,e,target,R,b.wrist_path(target,v))
 np.savez_compressed(D/(str(scene)+'_'+mode+'.npz'),waist_deg_by_time=q1+q2,object_and_wrist=trace,preface=s,preface_contacts=signals,contacts=signal)
 ok=bool(r['Y4'] and not (r['deep_any'] or r['self_any'] or prehit) and moved<=2 and abs(settle_angle-20)<=1.)
 return dict(scene=scene,mode=mode,waist_before_grasp_deg=settle_angle,waist_final_deg=q2[-1][1],collision_during_preface=int(prehit),object_motion_before_grasp_mm=moved,lift=r['Y2'],raw_place=r['Y4'],qualified=int(ok),why=r['reason'])
if __name__=='__main__':
 cache=w.p.init();b=w.p.b;w.b=b;w.base=b.ex.model(k)
 src=D.parent/'TASK_25_WAIST_STATIC_GATE'
 p=json.loads((src/'PROTOCOL.json').read_text())['data']['hard'];c=p['bank'][0]['c']
 rows=[r for r in csv.DictReader(open(src/'PAIRED.csv')) if r['band']=='hard' and r['method']=='preset' and r['place']=='1']
 assert len(rows)==3 and all(r['yaw']=='0' and r['pitch']=='20' for r in rows)
 outputs=[]
 for r in rows:
  scene=int(r['scene']);e=np.array(p['cases'][scene]['pose'])
  m=w.model(0,20);cmd,why,_=cache['arm_plan'](m,e,c,*b.pose_world(e,c));assert not why
  for mode in ('starts_tilted','from_upright'):
   x=trial(scene,e,cmd,mode);outputs.append(x);print(x,flush=True)
 b.write(D/'PAIRED.csv',outputs)
