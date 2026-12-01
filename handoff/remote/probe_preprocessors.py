"""CPU-only comparison of both saved processor pipelines on the same raw inputs."""
import argparse,json,os
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
import numpy as np
import torch
from PIL import Image
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors

p=argparse.ArgumentParser()
p.add_argument('--workspace',type=Path,required=True)
p.add_argument('--base',type=Path,required=True)
p.add_argument('--vlm',required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--local-files',action='store_true')
a=p.parse_args()
cfg=PreTrainedConfig.from_pretrained(str(a.base),local_files_only=True)
pre,post=make_pre_post_processors(cfg,str(a.workspace/'payload/clean'),preprocessor_overrides={
    'device_processor':{'device':'cpu'},'tokenizer_processor':{'tokenizer_name':a.vlm}})
if a.local_files:
    directory=a.workspace/'remote_files'
    trace=json.loads((directory/'pilot_positions__videos__image_00.json').read_text())
else:
    directory=a.workspace
    trace=json.loads((directory/'pilot_positions/videos/image_00.json').read_text())
batch={'observation.state':torch.tensor([trace[0]['state']],dtype=torch.float32),
       'task':['put the yellow and white mug in the microwave and close it']}
for key in ('image','image2'):
    pixels=np.asarray(Image.open(directory/f'simulation_initial_{key}.png').convert('RGB')).copy()
    batch['observation.images.'+key]=torch.from_numpy(pixels).permute(2,0,1).unsqueeze(0).float()/255
batch=pre(batch)
arrays={k:v.cpu().numpy() for k,v in batch.items() if torch.is_tensor(v)}
a.output.mkdir(exist_ok=False)
np.savez_compressed(a.output/'arrays.npz',**arrays)
(a.output/'report.json').write_text(json.dumps({'status':'preprocessor_probe_complete','tensor_shapes':{k:list(v.shape) for k,v in arrays.items()},'task':batch.get('task')},indent=2))
print('PREPROCESSOR_PROBE_COMPLETE',flush=True)
