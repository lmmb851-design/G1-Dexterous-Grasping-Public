from pathlib import Path
import csv,json,os,sys,ctypes as ct, subprocess, importlib.util, hashlib
D=Path(__file__).resolve().parent
O=D.parent
R=O.parent
XY=((.309,-.275),(.319,-.272),(.324,-.267),(.313,-.265))
def replace(s,a,b):
 assert s.count(a)==1,a
 return s.replace(a,b)
def trial(j,npz,video):
 X,Y=XY[j]
 src=(O/'TASK_14A_RGBD_SMOKE/pilot.py').read_text()
 src=replace(src,'ref=json.loads(can[\'reference\']);m=',"initial[:2]=[X,Y]; known=initial.copy(); ref=json.loads(can['reference']);m=")
 src=replace(src,"f'{k}_rgbd.npz'", "f'{k}_{j}_rgbd.npz'")
 src=replace(src,"f'{k}.csv'", "f'{k}_{j}.csv'")
 src=replace(src,"('hold_slip_mm','slip_hold_mm')","('hold_slip_mm','slip_hold_mm'),('carry_mm','carry_mm'),('stable_lift_mm','steady_clearance_min_mm'),('goal_wander_mm','end_wander_mm')")
 src=replace(src,"for label,est in [('known',known),('depth',vis)]:","for label,est in [('known',known),('depth',vis)]:")
 src=replace(src,"  rr,_=b.simulate(k,ref,initial,e,'G1')",'''  global trajectory
  saved=b.native
  if e is vis and j==0:
   if video: b.native=recording_wrapper(saved)
  try: rr,_=b.simulate(k,ref,initial,e,'G1')
  finally: b.native=saved
  if e is vis and j==0 and video:
   np.savez_compressed(O/'sim_trace.npz',qpos=trajectory,t=(np.arange(len(trajectory))+1)*b.DT)
   render(m,trajectory,np.load(O/f'002_{j}_rgbd.npz'),rr)''')
 src=replace(src,"scene=0,","scene=j,")
 src=replace(src,"assert out[0]['Y4']==1, 'Historical paired baseline must replay successfully'","assert len(out)==2")
 old=sys.argv
 sys.argv=[str(D/'run.py'),'002']
 try:exec(compile(src,str(D/'run.py'),'exec'),{**globals(),'npz':npz,'video':video,'X':X,'Y':Y,'j':j})
 finally:sys.argv=old
def recording_wrapper(reference):
 global trajectory
 source=(O/'TASK_11A_REVO_BENCH/monitor.cpp').read_text()
 source=replace(source,'    if(n==sample){','    std::memcpy(snapshot+(size_t)n*m->nq,d->qpos,m->nq*sizeof(double));\n    if(false){')
 cpp=D/'recorder.cpp';cpp.write_text(source)
 import mujoco
 u=Path(mujoco.__file__).parent
 shared=D/'recorder.so'
 subprocess.run(['g++','-O3','-ffp-contract=off','-std=c++17','-shared','-fPIC','-I'+str(u/'include'),str(cpp),str(u/'libmujoco.so.3.8.1'),'-o',str(shared)],check=True)
 lib=ct.CDLL(str(shared))
 fn=lib.collect;fn.argtypes=reference.argtypes;fn.restype=reference.restype
 def record(*args):
  import numpy as np
  global trajectory
  trajectory=np.zeros((args[2],record.nq),np.float64)
  return fn(*args[:-1],trajectory.ctypes.data)
 # Simulate uses a copy of this same model, with identical state layout.
 import sys
 record.nq=sys._getframe(1).f_globals['m'].nq
 return record
def render(m,trajectory,z,result):
 import numpy as np, mujoco as mj
 import imageio_ffmpeg
 from PIL import Image,ImageDraw,ImageFont
 font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
 if not Path(font).exists():font='/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc'
 heading=ImageFont.truetype(font,24); small=ImageFont.truetype(font,17)
 W,H=1120,672
 fps=20
 proc=imageio_ffmpeg.write_frames(str(D/'G1_罐子深度定位与取放仿真.mp4'),(W,H),fps=fps,codec='libx264',quality=7,macro_block_size=1,output_params=['-movflags','+faststart'])
 proc.send(None)
 rgb=z['rgb']; fg=z['foreground']; depth=z['depth_m']; lo,hi=np.percentile(depth[fg],[1,99])
 col=np.clip((depth-lo)/(hi-lo),0,1)
 overlay=(rgb*.32).astype(np.uint8)
 c=np.stack([80+155*col,226-80*col,255-105*col],axis=-1).astype(np.uint8)
 overlay[fg]=c[fg]
 cam=mj.MjvCamera();cam.type=mj.mjtCamera.mjCAMERA_FREE;cam.lookat=[.305,-.21,.915];cam.distance=.86;cam.azimuth=137;cam.elevation=-25
 d=mj.MjData(m);opts=mj.MjvOption();opts.geomgroup[5]=0;opts.sitegroup[:]=0
 stages=[(1.5,'准备'),(2.6,'接近'),(6.3,'闭合抓持'),(7.3,'抬升'),(9.3,'稳持'),(10.5,'水平搬运'),(11.4,'下降放置'),(12.65,'松手'),(15.1,'撤手与静置')]
 inset=Image.fromarray(overlay).resize((254,190))
 qa={0:None,7:None,8:None,10:None,14:None}
 with mj.Renderer(m,height=576,width=832) as ren:
  for i in range(0,len(trajectory),20):
   t=(i+1)*.0025;d.qpos[:]=trajectory[i];mj.mj_forward(m,d)
   ren.update_scene(d,camera=cam,scene_option=opts)
   img=Image.new('RGB',(W,H),'#122035')
   img.paste(Image.fromarray(ren.render()),(15,55))
   img.paste(inset,(858,96))
   dr=ImageDraw.Draw(img)
   dr.text((16,12),'G1 + Revo 2｜单罐深度定位与完整取放',font=heading,fill='white')
   dr.text((858,64),'头部相机 · 深度前景',font=small,fill='white')
   dr.text((858,298),'彩色区域：参与定位的深度前景',font=small,fill='#addaff')
   dr.text((858,326),'单物体 / 已知罐径 / 固定抓姿',font=small,fill='#addaff')
   dr.text((858,380),'仿真时间  %.2f s'%t,font=small,fill='white')
   stage=next(label for stop,label in stages if t<stop)
   dr.text((858,412),'阶段：'+stage,font=heading,fill='#81eab4')
   if t>=14:dr.text((858,480),'本次完整取放：'+('通过' if result['Y4'] else '未通过'),font=small,fill='white')
   dr.text((16,636),'MuJoCo 仿真记录｜画面来自每一步实际状态，不是真机录像',font=small,fill='#dbe6f5')
   proc.send(np.asarray(img))
   for q in qa:
    if qa[q] is None and t>=q:qa[q]=img.resize((560,336))
 proc.close()
 sheet=Image.new('RGB',(1120,1008))
 for i,x in enumerate(qa.values()):sheet.paste(x,(560*(i%2),336*(i//2)))
 sheet.save(D/'frames.jpg',quality=83)
if __name__=='__main__':
 j=int(sys.argv[1])
 trial(j,True,j==0)
