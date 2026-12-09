"""Exercise official DP3 forward/backward, EMA checkpoint load and action generation."""
import tempfile
import time
from pathlib import Path
import numpy as np
import torch
from model import build_model,make_normalizer,load_checkpoint
from project import load_config,save_json,ROOT

def main():
    torch.set_num_threads(8);torch.manual_seed(42)
    cfg=load_config();batch=cfg['training']['batch_size'];pc=cfg['point_cloud']['num_points']
    norm=make_normalizer({'agent_pos':np.random.default_rng(42).normal(size=(100,16)).astype('float32'),
        'action':np.random.default_rng(43).normal(size=(100,16)).astype('float32'),
        'point_cloud':np.random.default_rng(44).normal(size=(100,3)).astype('float32')})
    m=build_model(cfg,norm).cuda();optimizer=torch.optim.AdamW(m.parameters(),lr=.0001)
    data={'obs':{'agent_pos':torch.randn(batch,2,16,device='cuda'),
        'point_cloud':torch.randn(batch,2,pc,3,device='cuda')},'action':torch.randn(batch,16,16,device='cuda')}
    started=time.monotonic();losses=[]
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):loss,_=m.compute_loss(data)
        loss.backward();optimizer.step();losses.append(loss.item())
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        f=Path(tmp)/'check.pt';torch.save({'config':cfg,'ema':m.state_dict(),'step':2},f)
        restored,checkpoint=load_checkpoint(f)
        obs={k:v[:1] for k,v in data['obs'].items()}
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):actions=restored.predict_action(obs)['action']
        assert actions.shape==(1,8,16) and torch.isfinite(actions).all()
    save_json(ROOT/'gpu_checks.json',{'success':True,'synthetic_test_only':True,'gpu':torch.cuda.get_device_name(0),
        'losses':losses,'action_shape':list(actions.shape),'parameters':sum(p.numel() for p in m.parameters()),
        'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9,'seconds':time.monotonic()-started})
    print((ROOT/'gpu_checks.json').read_text())

if __name__=='__main__':main()
