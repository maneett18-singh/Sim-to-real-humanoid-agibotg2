"""Export existing iDP3 keys, preserving next-command labels and gripper meaning."""
import json
import hashlib
from pathlib import Path
import h5py
import numpy as np
import zarr
from numcodecs import Blosc
from configuration import save_json


def export_dataset(output,episodes):
    destination=output/'dataset.zarr'
    if destination.exists():
        old=zarr.open(str(destination),mode='r')
        if old.attrs.get('complete') and old.attrs.get('source_episodes')==[str(output/p) for p in episodes]:return
    lengths=[]
    for episode in episodes:
        with h5py.File(output/episode/'episode.hdf5') as h:lengths.append(len(h['timestamp']))
    total=sum(lengths);temporary=output/'dataset.partial.zarr'
    r=zarr.open(str(temporary),mode='w');compressor=Blosc(cname='zstd',clevel=3,shuffle=Blosc.BITSHUFFLE)
    for name,shape in [('point_cloud',(4096,3)),('point_cloud_clean',(4096,3)),('state',(16,)),('action',(16,)),('camera_pose',(7,)),('timestamp',())]:
        r.create_dataset('data/'+name,shape=(total,)+shape,chunks=(min(32,total),)+shape,
            dtype='float64' if name=='timestamp' else 'float32',compressor=compressor)
    ends=np.cumsum(lengths);r.create_dataset('meta/episode_ends',data=ends)
    start=0
    for i,(episode,n) in enumerate(zip(episodes,lengths)):
        with h5py.File(output/episode/'episode.hdf5') as h:
            assert h.attrs['success'] and h.attrs['complete']
            names=h['joint_names'].asstr()[:].tolist();arms=[names.index(key) for key in h['arm_joint_names'].asstr()[:]]
            fingers=[names.index(f'idx{number}_gripper_{side}_outer_joint1') for number,side in [(41,'l'),(81,'r')]]
            joints=h['state/joint/position'][:]
            state=np.c_[joints[:,arms],np.clip(joints[:,fingers]/(np.pi/4),0,1)].astype(np.float32)
            raw=np.c_[h['action/arm_position'][:],(h['action/gripper_velocity'][:]>0).astype(np.float32)]
            action=raw[np.minimum(np.arange(n)+1,n-1)].astype(np.float32)
            sl=slice(start,start+n);r['data/state'][sl]=state;r['data/action'][sl]=action
            r['data/camera_pose'][sl]=h['state/camera/head/pose'][:]
            r['data/timestamp'][sl]=h['timestamp'][:]
            if not np.allclose(np.diff(h['timestamp'][:]),1/30,atol=1e-5):raise ValueError('Noncontinuous timestamps')
            for name in ['point_cloud','point_cloud_clean']:
                values=h['observation/'+name][:]
                if values.shape!=(n,4096,3) or not np.isfinite(values).all():raise ValueError('Invalid points')
                r['data/'+name][sl]=values
            if not np.isfinite(state).all() or not np.isfinite(action).all():raise ValueError('Nonfinite state/action')
        start+=n
    cfg=json.loads((output/'config.json').read_text())
    samples=[json.loads((output/p/'sample.json').read_text()) for p in episodes]
    signature=hashlib.sha256(json.dumps({'config':cfg,'samples':samples},sort_keys=True).encode()).hexdigest()
    r.attrs.update(complete=True,fps=30,point_cloud_frame='camera_optical',action_offset_frames=1,
        signature=signature,config=cfg,validation_episodes=[],
        episode_scenarios=[s.get('scenario_id','ungrouped') for s in samples],
        episode_bin_families=[s['family'] for s in samples],
        action_order='left arm 7, right arm 7, left gripper, right gripper',gripper_semantics='0 closed, 1 open',
        source_episodes=[str(output/p) for p in episodes],split='training pilot; held-out scenario definitions separate',
        schema='g2_idp3_generated_v1')
    if destination.exists():
        import time
        destination.rename(output/f'dataset_previous_{time.time_ns()}.zarr')
    temporary.rename(destination)
    save_json(output/'export_result.json',{'success':True,'episodes':len(episodes),'frames':total,'dataset':str(destination),
        'signature':signature,'exporter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
