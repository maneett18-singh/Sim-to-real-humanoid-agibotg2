"""Required data checks, performed once before real training."""
import json
from pathlib import Path
import h5py
import numpy as np
import zarr
from project import load_config,path,ROOT,save_json

def check(cfg=None):
    cfg=cfg or load_config();r=zarr.open(str(path(cfg['data']['output'])),mode='r')
    if not r.attrs.get('complete'):raise ValueError('Incomplete Zarr dataset')
    if r['data/point_cloud'].shape[1:]!=(4096,3):raise ValueError('Expected 4096 XYZ head points')
    if r.attrs['config']['point_cloud']['frame']!='camera_optical':raise ValueError('Expected original iDP3 camera coordinates')
    sources=r.attrs['source_episodes'];ends=np.asarray(r['meta/episode_ends']);start=0
    if len(sources)!=cfg['data']['num_episodes'] or len(ends)!=len(sources):raise ValueError('Episode count mismatch')
    for i,(source,end) in enumerate(zip(sources,ends)):
        sl=slice(start,int(end));start=int(end)
        with h5py.File(Path(source)/'motion.hdf5') as h:
            names=h['joint_names'].asstr()[:].tolist()
            indices=[names.index(name) for name in h['arm_joint_names'].asstr()[:]]
            state=np.asarray(r['data/state'][sl]);action=np.asarray(r['data/action'][sl]);n=len(state)
            np.testing.assert_allclose(state[:,:14],h['state/joint/position'][:][:,indices],atol=1e-5)
            np.testing.assert_allclose(action[:,:14],h['action/arm_position'][:][np.minimum(np.arange(n)+1,n-1)],atol=1e-5)
            np.testing.assert_allclose(r['data/timestamp'][sl],h['timestamp'][:],atol=1e-7)
            np.testing.assert_allclose(np.diff(r['data/timestamp'][sl]),1/30,atol=1e-5)
        for key in ['point_cloud','state','action','camera_pose']+(['camera_poses'] if 'camera_poses' in r['data'] else []):
            if not np.isfinite(r['data/'+key][sl]).all():raise ValueError(f'Nonfinite episode {i} {key}')
    from dataset import G2Dataset
    train=G2Dataset(path(cfg['data']['output']),cfg);val=G2Dataset(path(cfg['data']['output']),cfg,True)
    if set(train.indices)&set(val.indices):raise ValueError('Train/validation leakage')
    save_json(ROOT/'dataset_checks.json',{'success':True,'signature':r.attrs['signature'],'episodes':len(ends),'frames':int(ends[-1]),
        'train_frames':len(train),'validation_frames':len(val),'held_out':val.episodes,
        'action_timing':'same next-command labels as ACT','all_arrays_finite':True,
        'camera_poses_and_timestamps_preserved':True})
    print((ROOT/'dataset_checks.json').read_text())

if __name__=='__main__':check()
