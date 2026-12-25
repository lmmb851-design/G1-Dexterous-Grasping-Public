"""Render one actual frozen-pose hold frame per object."""
from run import *

def render(k,m,snapshot,path):
    d=mj.MjData(m)
    d.qpos[:]=snapshot[:m.nq];d.qvel[:]=snapshot[m.nq:]
    mj.mj_forward(m,d)
    obj=d.xpos[m.body('target').id]
    palm=d.xpos[m.body('right_base_link').id]
    camera=mj.MjvCamera()
    camera.lookat[:]=(obj+palm)/2+[0,0,.025]
    camera.distance=.44 if k!='021' else .58
    # View across the grasp, with a slight elevation to see finger contact.
    delta=palm-obj
    camera.azimuth=float(np.degrees(np.arctan2(delta[1],delta[0]))+65)
    camera.elevation=-23
    option=mj.MjvOption()
    option.geomgroup[5]=0
    option.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT]=True
    with mj.Renderer(m,height=600,width=800) as rdr:
        rdr.update_scene(d,camera=camera,scene_option=option)
        pixels=rdr.render()
        from PIL import Image
        Image.fromarray(pixels).save(path)

def main():
    best=json.load(open(OUT/'BEST.json'))
    rows=read(OUT/'REPEAT.csv')
    provenance=[]
    for k,v in best.items():
        c=v['parameters']
        rr=[r for r in rows if r['object_id']==k and r['mode']=='bench' and r['snapshot'] and r['full_action']=='1' and r['deep_any']=='0']
        if rr:
            r=min(rr,key=lambda a:float(a['slip_hold_mm']))
            est=np.array(json.loads(r['nominal_pose']))
            target,R,approach=pose_world(est,c)
            m=copy.copy(rig_model(k))
            m.body_pos[m.body('fixture').id]=target-approach
            m.body_quat[m.body('right_base_link').id]=ex.quat(R)
            d=mj.MjData(m);mj.mj_setConst(m,d)
            snap=np.array(json.loads(r['snapshot']))
            origin='repeat_scene_'+r['scene']
        else:
            truth=p.sc[k,'0'][0]
            result,shot=simulate(k,c,truth,truth,'bench',screenshot=True)
            assert shot is not None and result['Y2']==v['credible_Y2']
            m,snap=shot
            origin='nominal_frozen_search_pose_replay'
        render(k,m,snap,OUT/f'{k}_BEST.png')
        provenance.append(dict(object_id=k,file=f'{k}_BEST.png',source=origin,frame_s=8.85))
    write(OUT/'SCREENSHOT_SOURCE.csv',provenance)
if __name__=='__main__':main()
