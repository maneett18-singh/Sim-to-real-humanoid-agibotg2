"""Necessary batch-64 FP32 backward/inference test using real pilot head data."""
import copy
import time
import h5py
import numpy as np
import torch
import zarr
from project import ROOT, load_config, path, save_json
from model import build_model, make_normalizer
from check_config import check


def main():
    check(); cfg = load_config(); torch.set_num_threads(8); torch.manual_seed(cfg['seed'])
    original = zarr.open(str(ROOT.parent/'g2_dp3_training/datasets/g2_lift_54.zarr'), mode='r')
    ends = np.asarray(original['meta/episode_ends']); starts = np.r_[0, ends[:-1]]
    train_rows = np.concatenate([np.arange(start, end) for i, (start, end) in enumerate(zip(starts, ends))
                                if i not in cfg['data']['validation_episodes']])
    with h5py.File(path(cfg['data']['capture'])/'episode_000000/point_cloud.hdf5') as capture:
        points = capture['point_cloud'][:]
    states = original['data/state'][:len(points)]; actions = original['data/action'][:len(points)]
    indices = np.random.RandomState(cfg['seed']).randint(0, len(points), cfg['training']['batch_size'])
    obs_indices = np.maximum(indices[:, None]+np.array([-1, 0]), 0)
    action_indices = np.clip(indices[:, None]-1+np.arange(cfg['policy']['horizon']), 0, len(points)-1)
    batch = {'obs': {'agent_pos': torch.tensor(states[obs_indices], device='cuda'),
                     'point_cloud': torch.tensor(points[obs_indices], device='cuda')},
             'action': torch.tensor(actions[action_indices], device='cuda')}
    normalizer = make_normalizer({'action': original['data/action'][:][train_rows]})
    model = build_model(cfg, normalizer).cuda(); ema = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['training']['learning_rate'],
        betas=tuple(cfg['training']['optimizer_betas']), weight_decay=cfg['training']['weight_decay'])
    started = time.monotonic()
    losses = []
    for _ in range(5):
        optimizer.zero_grad(set_to_none=True); loss, _ = model.compute_loss(batch)
        assert torch.isfinite(loss); loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step(); losses.append(loss.item())
    torch.cuda.synchronize(); elapsed = time.monotonic()-started
    model.eval()
    with torch.inference_mode():
        output = model.predict_action({key: value[:1] for key, value in batch['obs'].items()})['action']
    assert output.shape == (1, 15, 16) and torch.isfinite(output).all()
    report = {'success': True, 'precision': 'float32', 'batch_size': len(indices), 'points': points.shape[1],
        'updates': 5, 'seconds': elapsed, 'updates_per_second': 5/elapsed,
        'peak_gpu_gib': torch.cuda.max_memory_allocated()/2**30, 'losses': losses,
        'prediction_shape': list(output.shape), 'training_started': False,
        'train_frames': len(train_rows), 'estimated_full_training_seconds':
            cfg['training']['epochs']*int(np.ceil(len(train_rows)/cfg['training']['batch_size']))*elapsed/5}
    save_json(ROOT/'gpu_checks.json', report); print(report, flush=True)


if __name__ == '__main__':main()
