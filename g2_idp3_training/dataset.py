"""Episode-safe sequences. The action at observation t retains ACT's next-command label."""
import json
from pathlib import Path
import numpy as np
import torch
import zarr
from torch.utils.data import Dataset

class G2Dataset(Dataset):
    def __init__(self,filename,cfg,validation=False):
        filename=Path(filename).resolve()
        if not (filename/'.zgroup').is_file():
            raise FileNotFoundError(f'Dataset not prepared yet: {filename}. Wait for head-depth capture and Zarr export to complete.')
        self.root=zarr.open(str(filename),mode='r')
        if not self.root.attrs.get('complete'):raise ValueError(f'Dataset export is incomplete: {filename}')
        self.cfg=cfg;self.ends=np.asarray(self.root['meta/episode_ends'])
        self.starts=np.r_[0,self.ends[:-1]]
        held=set(cfg['data']['validation_episodes'])
        self.episodes=[i for i in range(len(self.ends)) if (i in held)==validation]
        self.indices=(np.concatenate([np.arange(self.starts[i],self.ends[i]) for i in self.episodes])
                      if self.episodes else np.empty(0,dtype=np.int64))
        # ~0.5 GB of points fits comfortably in host RAM. Decode once instead of
        # repeatedly decompressing overlapping 64-frame Zarr chunks every batch.
        self.arrays={key:np.asarray(self.root['data/'+key]) for key in ['state','action','point_cloud']}

    def __len__(self):return len(self.indices)

    def sequence_indices(self,index):
        t=int(self.indices[index]); episode=int(np.searchsorted(self.ends,t,side='right'))
        start,end=int(self.starts[episode]),int(self.ends[episode])
        p=self.cfg['policy']; first=t-p['observation_steps']+1
        obs=np.clip(np.arange(first,t+1),start,end-1)
        actions=np.clip(np.arange(first,first+p['horizon']),start,end-1)
        return obs,actions

    def __getitem__(self,index):
        obs,actions=self.sequence_indices(index)
        return {'obs':{'agent_pos':torch.from_numpy(self.arrays['state'][obs]),
                       'point_cloud':torch.from_numpy(self.arrays['point_cloud'][obs])},
                'action':torch.from_numpy(self.arrays['action'][actions])}

    def normalization_arrays(self):
        return {'action':self.arrays['action'][self.indices]}
