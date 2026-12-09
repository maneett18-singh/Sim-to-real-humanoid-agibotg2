"""Verify copied settings against the pinned official YAML (no network)."""
import subprocess
import yaml
from project import ROOT, UPSTREAM_REVISION, load_config, save_json


def check(filename=None):
    repo = ROOT/'vendor/Improved-3D-Diffusion-Policy'
    actual = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    assert actual == UPSTREAM_REVISION
    official = yaml.safe_load((repo/'Improved-3D-Diffusion-Policy/diffusion_policy_3d/config/idp3.yaml').read_text())
    cfg = load_config(filename); p = cfg['policy']; t = cfg['training']
    pairs = {
        'points': (cfg['point_cloud']['num_points'], official['policy']['pointcloud_encoder_cfg']['num_points']),
        'observation_steps': (p['observation_steps'], official['n_obs_steps']),
        'horizon': (p['horizon'], official['horizon']),
        'execute_steps': (p['action_steps'], official['n_action_steps']),
        'inference_steps': (p['inference_steps'], official['policy']['num_inference_steps']),
        'down_dims': (p['down_dims'], official['policy']['down_dims']),
        'encoder_output': (p['encoder_output_dim'], official['policy']['pointcloud_encoder_cfg']['out_channels']),
        'diffusion_train_steps': (p['diffusion_train_steps'], official['policy']['noise_scheduler']['num_train_timesteps']),
        'prediction_type': (p['prediction_type'], official['policy']['noise_scheduler']['prediction_type']),
        'batch_size': (t['batch_size'], official['dataloader']['batch_size']),
        'workers': (t['num_workers'], official['dataloader']['num_workers']),
        'epochs': (t['epochs'], official['training']['num_epochs']),
        'learning_rate': (t['learning_rate'], official['optimizer']['lr']),
        'betas': (t['optimizer_betas'], official['optimizer']['betas']),
        'weight_decay': (t['weight_decay'], official['optimizer']['weight_decay']),
        'warmup_steps': (t['warmup_steps'], official['training']['lr_warmup_steps']),
        'ema_power': (t['ema_power'], official['ema']['power']),
        'ema_max_decay': (t['ema_decay'], official['ema']['max_value']),
        'checkpoint_epochs': (t['checkpoint_every_epochs'], official['training']['checkpoint_every']),
        'validation_epochs': (t['validate_every_epochs'], official['training']['val_every']),
    }
    duration_override = t['epochs'] != official['training']['num_epochs']
    for name, (ours, expected) in pairs.items():
        if name == 'epochs' and duration_override and t['epochs'] == 300:
            continue # User explicitly requested 300; pinned GitHub YAML uses 301.
        assert ours == expected, f'{name}: {ours} != official {expected}'
    report = {'success': True, 'revision': actual,
              'intentional_duration_override': {'max_steps':t.get('max_steps'),
                  'requested_epochs':t['epochs'],'github_epochs':official['training']['num_epochs']},
              'matched_settings': {key: values[0] for key, values in pairs.items()},
              'seed': '0 from official launch script; YAML alone defaults to 42',
              'adaptations': ['16-D G2 state/actions', 'configured split, train-only action stats',
                              'native Isaac camera instead of RealSense', 'TensorBoard/local checkpoints',
                              'CUDA 12.8 dependencies for RTX 5090']}
    save_json(ROOT/'config_checks.json', report)
    print('Official configuration check passed:', report)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--config')
    check(parser.parse_args().config)
