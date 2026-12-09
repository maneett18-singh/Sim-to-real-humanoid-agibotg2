"""Instantiate the original upstream DP3 model; G2 changes only input/action shapes."""
import sys
from pathlib import Path
import numpy as np
import torch
from diffusers import DDIMScheduler
from omegaconf import OmegaConf
from project import ROOT

sys.path.insert(0,str(ROOT/'vendor/3D-Diffusion-Policy/3D-Diffusion-Policy'))
from diffusion_policy_3d.policy.dp3 import DP3
from diffusion_policy_3d.model.common.normalizer import LinearNormalizer

def build_model(cfg,normalizer=None):
    p=cfg['policy']
    model=DP3(shape_meta=OmegaConf.create({'action':{'shape':[16]},'obs':{
        'agent_pos':{'shape':[16],'type':'low_dim'},
        'point_cloud':{'shape':[cfg['point_cloud']['num_points'],3],'type':'point_cloud'}}}),
        noise_scheduler=DDIMScheduler(num_train_timesteps=100,beta_start=.0001,beta_end=.02,
            beta_schedule='squaredcos_cap_v2',clip_sample=True,set_alpha_to_one=True,prediction_type='epsilon'),
        horizon=p['horizon'],n_action_steps=p['action_steps'],n_obs_steps=p['observation_steps'],
        num_inference_steps=p['inference_steps'],diffusion_step_embed_dim=128,
        down_dims=[512,1024,2048],encoder_output_dim=64,kernel_size=5,n_groups=8,
        obs_as_global_cond=True,condition_type='film',use_down_condition=True,
        use_mid_condition=True,use_up_condition=True,use_pc_color=False,
        pointcloud_encoder_cfg=OmegaConf.create({'in_channels':3,'out_channels':64,
            'use_layernorm':True,'final_norm':'layernorm'}))
    if normalizer is not None:model.set_normalizer(normalizer)
    return model

def make_normalizer(arrays):
    normalizer=LinearNormalizer()
    normalizer.fit({k:np.asarray(v,dtype=np.float32) for k,v in arrays.items()},last_n_dims=1,mode='limits')
    return normalizer

def load_checkpoint(filename,device='cuda:0'):
    checkpoint=torch.load(filename,map_location='cpu',weights_only=False)
    model=build_model(checkpoint['config'])
    model.load_state_dict(checkpoint['ema'])
    return model.to(device).eval(),checkpoint
