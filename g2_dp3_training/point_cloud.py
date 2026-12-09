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

def sample_points(points,cfg):
    points=np.asarray(points,dtype=np.float32)
    valid=np.isfinite(points).all(1)&(points>=cfg['crop_min']).all(1)&(points<=cfg['crop_max']).all(1)
    points=points[valid]
    if not len(points):raise ValueError('Head depth contains no points in the configured workspace')
    limit=cfg['candidate_limit']
    if len(points)>limit:points=points[np.linspace(0,len(points)-1,limit,dtype=np.int64)]
    count=cfg['num_points']
    if len(points)<count:return points[np.arange(count)%len(points)]
    return points[farthest_indices(points,count)]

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
