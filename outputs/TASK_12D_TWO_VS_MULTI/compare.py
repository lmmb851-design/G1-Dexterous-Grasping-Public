import copy,csv,hashlib,importlib.util,json
from pathlib import Path
from multiprocessing import Pool
D=Path(__file__).resolve().parent
src=D.parent/'TASK_11A_REVO_BENCH'/'run.py'
s=importlib.util.spec_from_file_location('base11',src)
b=importlib.util.module_from_spec(s);s.loader.exec_module(b)
np=b.np
OLD=b.arm_plan
HIST={(r['object_id'],int(r['scene'])):r for r in csv.DictReader((src.parent/'REPEAT.csv').open()) if r['mode']=='G1' and r['object_id'] in ('004','021')}
def job(pair):
 k,j=pair; h=HIST[pair]
 est,truth=[np.array(json.loads(h[f])) for f in ('nominal_pose','true_pose')]
 ref=json.loads(h['reference']);target,R,v=b.pose_world(est,ref)
 m=b.ex.model(k);b.ex.apply(m,'F1','P0')
 frozen,why,ik=OLD(m,est,ref,target,R,v)
 assert frozen is not None and ik and not why
 f=lambda x:hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
 arm_hash=f(frozen)
 ret=[]; base_hand=b.hand_commands(ref)
 for label in ('multi','thumb_index'):
  c=copy.deepcopy(ref)
  if label=='thumb_index':
   c['hand_close_6d'][3:]=c['hand_pregrasp_6d'][3:]
  H=b.hand_commands(c)
  np.testing.assert_array_equal(H[:,:3],base_hand[:,:3])
  np.testing.assert_array_equal(H[b.TIME<=2.6],base_hand[b.TIME<=2.6])
  assert c['palm_relative_pose']==ref['palm_relative_pose']
  def fixed(*_):return frozen.copy(),'',True
  b.arm_plan=fixed
  try:r,_=b.simulate(k,c,truth,est,'G1')
  finally:b.arm_plan=OLD
  assert f(frozen)==arm_hash
  if label=='multi':
   for n in ('Y1','Y2','Y3','Y4','full_hold2'):
    assert int(r[n])==int(h[n]),(k,j,n,r,h)
  ret.append(dict(object_id=k,scene=j,group=label,arm_command_sha256=arm_hash,seed=h['seed'],hidden_pose=h['true_pose'],hand_close_6d=json.dumps(c['hand_close_6d']),**r))
 return ret
if __name__=='__main__':
 keys=[key for key in sorted(HIST) if HIST[key]['planning_pass']=='1']
 assert len(keys)==13
 for k in ('004','021'):b.ex.model(k)
 with Pool(6) as po:rr=[r for rows in po.imap(job,keys,chunksize=1) for r in rows]
 assert len(rr)==26
 b.write(D/'PAIRS.csv',rr)
 for k in ('004','021','all'):
  for s in ('multi','thumb_index'):
   a=[r for r in rr if r['group']==s and (r['object_id']==k or k=='all')]
   print(k,s,len(a),{f:sum(int(r.get(f) or 0) for r in a) for f in ('Y1','Y2','full_hold2','Y3','Y4','self_pre','deep_pre')},flush=True)
