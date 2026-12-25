import hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
import point_transformer_v3 as ptv3
p=Path('cloud_input.npz')
with np.load(p,allow_pickle=False) as f:
 cloud=f['cloud_m']
assert cloud.shape==(5650,256,3) and cloud.dtype==np.float32 and np.isfinite(cloud).all()
weights=Path.home()/'g1_utonia_pilot_20261219'/'utonia_tiny.pth'
assert torch.cuda.is_available() and weights.is_file()
np.random.seed(492026);torch.manual_seed(492026)
torch.set_num_threads(2)
net=ptv3.load('utonia_tiny',device='cuda',precision='fp32',weights=str(weights),head=False,warmup=False).eval()
net.requires_grad_(False)
out=np.empty((len(cloud),486),dtype=np.float32)
start=time.perf_counter()
with torch.inference_mode():
 for i,pc in enumerate(cloud):
  z=np.zeros_like(pc)
  f=net.embed(pc,color=z,normal=z,scale=2.0,center=False)
  out[i]=torch.as_tensor(f).float().mean(0).cpu().numpy()
  if i==1: assert not np.array_equal(out[0],out[1])
  if (i+1)%100==0 or i+1==len(cloud):print(i+1,len(cloud),round(time.perf_counter()-start,1),flush=True)
assert np.isfinite(out).all()
np.save('UTONIA_EMBEDDINGS.npy',out,allow_pickle=False)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 return h.hexdigest()
Path('UTONIA_CACHE.json').write_text(json.dumps(dict(encoder='utonia_tiny',shape=list(out.shape),input_sha256=sha(p),weights_sha256=sha(weights),cache_sha256=sha(Path('UTONIA_EMBEDDINGS.npy')),frozen=True,elapsed_s=time.perf_counter()-start,device=torch.cuda.get_device_name(),torch=torch.__version__,peak_bytes=torch.cuda.max_memory_allocated()),indent=2))

