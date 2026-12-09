"""Tests for coordinate frames, sampling, episode boundaries and held-out isolation."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import zarr
from dataset import G2Dataset
from point_cloud import pose_matrix,depth_to_points,sample_points

class DataTests(unittest.TestCase):
    def test_camera_axes_and_translation(self):
        cfg={'crop_min':[-10,-10,-10],'crop_max':[10,10,10],'num_points':4,
             'candidate_limit':8192,'depth_range_m':[.01,5.]}
        K=np.eye(3);camera=pose_matrix([1,2,3,1,0,0,0]);base=pose_matrix([.5,0,0,1,0,0,0])
        points=depth_to_points(np.ones((2,2)),K,camera,base,cfg)
        expected=np.array([[.5,2,2],[1.5,2,2],[.5,1,2],[1.5,1,2]])
        np.testing.assert_allclose(points[np.lexsort(points.T)],expected[np.lexsort(expected.T)])

    def test_deterministic_sampling_and_empty_rejection(self):
        cfg={'crop_min':[-1,-1,-1],'crop_max':[1,1,1],'num_points':16,'candidate_limit':100}
        points=np.random.default_rng(42).uniform(-1,1,(200,3)).astype('float32')
        np.testing.assert_array_equal(sample_points(points,cfg),sample_points(points,cfg))
        self.assertEqual(sample_points(points[:2],cfg).shape,(16,3))
        with self.assertRaises(ValueError):sample_points(np.full((10,3),np.nan),cfg)

    def test_episode_boundaries_and_no_validation_leakage(self):
        cfg={'data':{'validation_episodes':[1]},'policy':{'observation_steps':2,'horizon':16}}
        with tempfile.TemporaryDirectory() as tmp:
            r=zarr.open(tmp,mode='w');r.create_dataset('meta/episode_ends',data=np.array([3,7,9]))
            for k,shape in [('state',(9,16)),('action',(9,16)),('point_cloud',(9,4,3))]:
                r.create_dataset('data/'+k,data=np.zeros(shape,dtype='float32'))
            train=G2Dataset(tmp,cfg);val=G2Dataset(tmp,cfg,validation=True)
            self.assertEqual(train.episodes,[0,2]);self.assertEqual(val.episodes,[1])
            self.assertFalse(set(train.indices)&set(val.indices))
            for dataset in [train,val]:
                for i in range(len(dataset)):
                    obs,actions=dataset.sequence_indices(i)
                    self.assertEqual(len(set(np.searchsorted(dataset.ends,np.r_[obs,actions],side='right'))),1)
            obs,actions=train.sequence_indices(0)
            np.testing.assert_array_equal(obs,[0,0]);self.assertEqual(actions[-1],2)

if __name__=='__main__':unittest.main()
