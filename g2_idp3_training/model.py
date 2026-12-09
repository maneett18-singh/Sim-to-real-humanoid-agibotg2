"""Official iDP3 network with G2's 16-D joints/actions and existing head XYZ."""
import sys
import numpy as np
import torch
from diffusers import DDIMScheduler
from omegaconf import OmegaConf
from project import ROOT

sys.path.insert(0, str(ROOT/'vendor/Improved-3D-Diffusion-Policy/Improved-3D-Diffusion-Policy'))
from diffusion_policy_3d.policy.diffusion_pointcloud_policy import DiffusionPointcloudPolicy
from diffusion_policy_3d.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer


def build_model(cfg, normalizer=None):
    p = cfg['policy']
    policy = DiffusionPointcloudPolicy(
        shape_meta=OmegaConf.create({'action': {'shape': [16]}, 'obs': {
            'agent_pos': {'shape': [16], 'type': 'low_dim'},
            'point_cloud': {'shape': [cfg['point_cloud']['num_points'], 3], 'type': 'point_cloud'}}}),
        noise_scheduler=DDIMScheduler(
            num_train_timesteps=p['diffusion_train_steps'], beta_start=.0001, beta_end=.02,
            beta_schedule='squaredcos_cap_v2', clip_sample=True, set_alpha_to_one=True,
            steps_offset=0, prediction_type=p['prediction_type']),
        horizon=p['horizon'], n_action_steps=p['action_steps'], n_obs_steps=p['observation_steps'],
        num_inference_steps=p['inference_steps'], obs_as_global_cond=True,
        diffusion_step_embed_dim=128, down_dims=p['down_dims'], kernel_size=5, n_groups=8,
        condition_type='film', use_down_condition=True, use_mid_condition=True, use_up_condition=True,
        use_pc_color=False, pointnet_type='multi_stage_pointnet', point_downsample=True,
        use_point_crop=True, use_image=False,
        pointcloud_encoder_cfg=OmegaConf.create({'in_channels': 3,
            'out_channels': p['encoder_output_dim'], 'use_layernorm': True,
            'final_norm': 'layernorm', 'normal_channel': False,
            'num_points': cfg['point_cloud']['num_points']}))
    if normalizer is not None:
        policy.set_normalizer(normalizer)
    return policy


def make_normalizer(arrays):
    normalizer = LinearNormalizer()
    # Official GR1DexDataset3D normalizes actions only; XYZ/state remain raw.
    normalizer.fit({'action': np.asarray(arrays['action'], dtype=np.float32)}, last_n_dims=1, mode='limits')
    normalizer['agent_pos'] = SingleFieldLinearNormalizer.create_identity()
    normalizer['point_cloud'] = SingleFieldLinearNormalizer.create_identity()
    return normalizer


def load_checkpoint(filename, device='cuda:0'):
    checkpoint = torch.load(filename, map_location='cpu', weights_only=False)
    model = build_model(checkpoint['config'])
    model.load_state_dict(checkpoint['ema'])
    return model.to(device).eval(), checkpoint
