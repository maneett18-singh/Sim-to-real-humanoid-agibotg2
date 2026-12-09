"""Shared offline/live geometry. Input depth is optical-axis distance, in metres."""
import numpy as np
from numba import njit

def pose_matrix(pose):
    """World-from-USD-camera pose: xyz + quaternion wxyz, forward -Z, up +Y."""
    x,y,z=pose[:3]; w,qx,qy,qz=np.asarray(pose[3:])/np.linalg.norm(pose[3:])
    result=np.eye(4)
    result[:3,:3]=[[1-2*(qy*qy+qz*qz),2*(qx*qy-qz*w),2*(qx*qz+qy*w)],
                   [2*(qx*qy+qz*w),1-2*(qx*qx+qz*qz),2*(qy*qz-qx*w)],
                   [2*(qx*qz-qy*w),2*(qy*qz+qx*w),1-2*(qx*qx+qy*qy)]]
    result[:3,3]=[x,y,z]
    return result

@njit(cache=True)
def farthest_indices(points,count):
    """Exact deterministic FPS of the supplied candidates; starts at index 0."""
    n=len(points); result=np.empty(count,np.int64); distances=np.full(n,np.inf)
    selected=0
    for i in range(count):
        result[i]=selected; best=-1.; next_index=0
        for j in range(n):
            distance=0.
            for k in range(3):distance+=(points[selected,k]-points[j,k])**2
            distances[j]=min(distances[j],distance)
            if distances[j]>best:best=distances[j];next_index=j
        selected=next_index
    return result

def sample_points(points,cfg,rng=None):
    points=np.asarray(points,dtype=np.float32)
    near,far=cfg['depth_range_m']
    valid=np.isfinite(points).all(1)&(points[:,2]>near)&(points[:,2]<far)
    points=points[valid]
    if not len(points):raise ValueError('No head depth within the official 0.1–1.0 m range')
    # Match upstream multi_realsense.grid_sample_pcd and random sampling,
    # including its replacement sampling and zero-padding behavior.
    grid=np.floor(points/cfg['voxel_size_m']).astype(np.int64)
    keys=grid[:,0]+grid[:,1]*10000+grid[:,2]*100000000
    _,indices=np.unique(keys,return_index=True)
    points=points[indices]
    count=cfg['num_points']
    rng=rng if rng is not None else np.random.RandomState(0)
    if len(points)<count:
        points=np.concatenate([points,np.zeros((count-len(points),3),dtype=np.float32)])
    else:
        points=points[rng.choice(len(points),count,replace=True)]
    rng.shuffle(points)
    return points.astype(np.float32)

def depth_to_points(depth,K,world_from_camera,world_from_base,cfg):
    depth=np.asarray(depth)
    v,u=np.indices(depth.shape)
    good=np.isfinite(depth)&(depth>cfg['depth_range_m'][0])&(depth<cfg['depth_range_m'][1])
    z=depth[good]
    # Image convention (+X right,+Y down,+Z forward) -> USD camera convention.
    camera=np.stack([(u[good]-K[0,2])*z/K[0,0],-(v[good]-K[1,2])*z/K[1,1],-z],axis=1)
    base_from_camera=np.linalg.inv(world_from_base)@world_from_camera
    points=camera@base_from_camera[:3,:3].T+base_from_camera[:3,3]
    return sample_points(points,cfg)
