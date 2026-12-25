import csv,json,runpy,sys
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
import numpy as np
dest,validation,prior=map(lambda x:Path(x).resolve(),sys.argv[1:])
sys.argv=['validate',str(prior)]
U=runpy.run_path(str(validation/'validate.py'))
G=U['replay_pair'].__globals__
X,b,N=U['X'],U['b'],U['N'];mj=b.mj
N['D']=dest
G['D']=dest
mesh=U['trimesh'].load_mesh(prior/'work/t5/assets/021.obj',process=False)
sample,_=U['trimesh'].sample.sample_surface(mesh,24000,seed=321219)
G['mesh_tree']=U['cKDTree'](sample)
P=json.loads((validation/'PROTOCOL.json').read_text())
cases={r['scene']:r for r in P['cases']}
reference={(r['scene'],r['group']):r for r in csv.DictReader(open(validation/'PAIRED.csv'))}
snaps=[];models=[]
collect=N['collect']
def capture(m,d,*args):
 if not models:models.append(m)
 orig=b.native
 def wrapped(*a):
  result=orig(*a)
  if result==0: snaps.append((float(d.time),d.qpos.copy()))
  return result
 b.native=wrapped
 try:return collect(m,d,*args)
 finally:b.native=orig
N['collect']=capture
pairs,attempts=U['replay_pair'](cases['B12'])
assert all(str(r[k])==reference[(r['scene'],r['group'])][k] for r in pairs for k in ('plan','lift','place','reason','selected_deg','extra_calls'))
assert pairs[1]['place']==1 and pairs[0]['plan']==0 and len(models)==1 and len(snaps)>800
with np.load(dest/'B12_B_from_upright.npz') as actual,np.load(validation/'B12_B_from_upright.npz') as original:
 delta={k:float(np.max(np.abs(actual[k]-original[k]))) for k in ('object_and_wrist','contacts','preface','preface_contacts')}
 assert all(v<1e-10 for v in delta.values()),delta
for k in ('A','B'):
 r=reference[('B14',k)];assert r['plan']=='0' and r['reason']=='ik_0'
m=models[0];d=mj.MjData(m)
qf=snaps[0][1].copy()
starttruth=np.asarray(cases['B12']['pose'])
oq=int(m.joint('object_free').qposadr[0])
width,height=960,540
m.vis.global_.offwidth=width;m.vis.global_.offheight=height
cam=mj.MjvCamera();cam.type=mj.mjtCamera.mjCAMERA_FREE;cam.lookat=[.35,-.245,.965];cam.distance=.88;cam.azimuth=137;cam.elevation=-24
opt=mj.MjvOption();opt.geomgroup[5]=0
fontpath='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
f=lambda n:ImageFont.truetype(fontpath,n,index=2)
fonts={i:f(i) for i in (18,22,27,31)}
def frame(renderer,q,left,right,sub,tag):
 d.qpos[:]=q;mj.mj_forward(m,d)
 renderer.update_scene(d,camera=cam,scene_option=opt)
 im=Image.fromarray(renderer.render().copy());draw=ImageDraw.Draw(im)
 draw.rectangle((0,0,width,76),fill='#101a2a');draw.rectangle((0,486,width,height),fill='#101a2a')
 draw.text((24,10),left,font=fonts[31],fill='#ffffff')
 draw.text((25,51),sub,font=fonts[18],fill='#b5cde1')
 draw.text((934,24),tag,font=fonts[22],fill='#9bccff',anchor='ra')
 draw.text((24,499),right,font=fonts[22],fill='#ffffff')
 return im
out=dest/'G1仿真_备用进手方向对照.mp4'
writer=imageio_ffmpeg.write_frames(str(out),(width,height),fps=25,codec='libx264',quality=7,output_params=['-movflags','+faststart'])
writer.send(None)
with mj.Renderer(m,height=height,width=width) as renderer:
 q0=qf.copy();q0[oq:oq+7]=starttruth
 i=frame(renderer,q0,'B12｜原方向：规划拒绝','4 次原方向规划均在预抓取逆解失败；没有执行动作。','G1＋Revo 2 · MuJoCo 仿真','同一摆位 · 基线')
 i.save(dest/'01_原方向拒绝.png')
 for _ in range(50):writer.send(np.asarray(i))
 for j,(timestamp,q) in enumerate(snaps[::2]):
  t=timestamp-2.5
  if 3.6<t<5.9 or 7.8<t<9.1:continue
  stage='腰臂准备' if t<1.5 else '从备用方向进手' if t<2.6 else '闭合夹持' if t<6.3 else '抬升并稳持' if t<9.3 else '搬运' if t<10.6 else '下降与释放' if t<12.65 else '撤手'
  i=frame(renderer,q,'B12｜回退方向：−15°',f'{stage}     仿真时间 {timestamp:05.2f} s','保留原抓取终点和手型 · 只改变进手方向','同一摆位 · 回退')
  if j and (abs(t-7.5)<.023 or abs(t-13.9)<.023):i.save(dest/f'frame_{t:.2f}.png')
  writer.send(np.asarray(i))
 for _ in range(25): writer.send(np.asarray(i))
 q0[oq:oq+7]=np.asarray(cases['B14']['pose'])
 fail=frame(renderer,q0,'B14｜两组都未找到路径','原方向 4 次＋备用方向 24 次均在预抓取逆解失败。','静态场景示意 · 无执行轨迹','失败对照')
 fail.save(dest/'02_回退仍失败.png')
 for _ in range(65):writer.send(np.asarray(fail))
writer.close()
(dest/'REPLAY_AUDIT.json').write_text(json.dumps(dict(case='B12',fallback_deg=-15,trial_trajectory_max_abs_delta=delta,snapshot_count=len(snaps),failed_static_case='B14',sim_motion=True,hardware=False),indent=2))
print('VERIFIED',str(out),out.stat().st_size,delta,flush=True)

