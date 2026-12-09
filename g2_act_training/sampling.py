"""Optional phase-based sampling, using TRAIN episodes only. No label changes."""
from pathlib import Path
import h5py
import numpy as np


def transition_weights(phase, gripper_velocity, settings):
    weights = np.array([settings['phase_weights'].get(str(name), 1.) for name in phase], dtype=np.float64)
    # Labels use next-recorded-command alignment. The frame immediately before
    # an open->close command already has a CLOSE target in the converted data.
    closing = np.flatnonzero(np.any((gripper_velocity[:-1] > 0) & (gripper_velocity[1:] < 0), axis=1))
    window = settings['transition_window_frames']
    for index in closing:
        start, end = max(0, index-window), min(len(weights), index+window+1)
        weights[start:end] = np.maximum(weights[start:end], settings['close_transition_weight'])
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError('Sampling weights must be positive and finite')
    return weights


def make_sampling_weights(manifest, settings, dataset):
    weights, phases, episode_ids = [], [], []
    for episode_id in manifest['train_episodes']:
        source = Path(manifest['source_episodes'][episode_id])
        with h5py.File(source/'motion.hdf5') as h:
            phase = h['phase'].asstr()[:]
            weights.append(transition_weights(phase, h['action/gripper_velocity'][:], settings))
            phases.extend(phase.tolist())
            episode_ids.extend([episode_id]*len(phase))
    weights, phases = np.concatenate(weights), np.array(phases)
    # Check the exact filtered LeRobot row ordering before assigning weights.
    actual_ids = dataset.hf_dataset.data.column('episode_index').to_numpy()
    if not np.array_equal(actual_ids, episode_ids) or len(weights) != len(dataset):
        raise ValueError('Sampling weights do not match the training dataset row ordering')
    summary = {'train_episode_ids': manifest['train_episodes'], 'total_frames': len(weights), 'phases': {}}
    for phase in dict.fromkeys(phases):
        mask = phases == phase
        summary['phases'][str(phase)] = {'frames': int(mask.sum()),
            'uniform_probability': float(mask.mean()), 'weighted_probability': float(weights[mask].sum()/weights.sum())}
    return weights, summary
