"""Coordinate-frame helpers. Quaternions in files are always w,x,y,z."""
import numpy as np


def transform(position, quaternion):
    from point_cloud import pose_matrix
    matrix=pose_matrix(np.r_[position,quaternion])
    return matrix


def pose_array(matrix):
    from scipy.spatial.transform import Rotation
    return np.r_[matrix[:3,3],np.roll(Rotation.from_matrix(matrix[:3,:3]).as_quat(),1)]


def grasp_transforms(bin_transform, task, geometry=None):
    # Calibrate bin-local grasps from the PROVEN 90-degree baseline. In that
    # baseline, grasp_x_offset_m was a world-X adjustment, not bin-local X.
    baseline_bin=np.eye(4)
    baseline_bin[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]]
    angle=np.deg2rad(task['grasp_pitch_deg'])
    pitch=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
    result=[]
    for i,(sign,rotation) in enumerate([(1,[[0,-1,0],[-1,0,0],[0,0,-1]]),(-1,[[0,1,0],[1,0,0],[0,0,-1]])]):
        baseline_hand=np.eye(4)
        baseline_hand[:3,:3]=pitch@np.array(rotation)
        baseline_hand[:3,3]=[task['grasp_x_offset_m'],sign*task['grasp_wall_y_m'],.22-task['grasp_below_rim_m']]
        bin_relative=np.linalg.inv(baseline_bin)@baseline_hand
        if geometry:
            # Both families share logical long-X, short-Y, bottom-Z coordinates.
            # Wall centres come from the actual colliders, not fixed CAD offsets.
            native_from_logical=np.array(geometry['native_from_logical'])
            axis=geometry['long_axis']
            center=native_from_logical[axis,3]
            bin_relative[0,3]=geometry['wall_centers'][i]-center
            bin_relative[2,3]=geometry['logical_height']-task['grasp_below_rim_m']
            result.append(bin_transform@native_from_logical@bin_relative)
        else:result.append(bin_transform@bin_relative)
    return result


def mesh_corners(vertices):
    low,high=vertices.min(0),vertices.max(0)
    return np.array([[x,y,z,1] for x in [low[0],high[0]] for y in [low[1],high[1]] for z in [low[2],high[2]]])


def mesh_boundary(vertices):
    from scipy.spatial import ConvexHull
    # The CAD part is irregular. Rotated bounding-box corners can lie below
    # the floor even when the actual part does not. Use its real convex hull,
    # matching the collision approximation, for the containment check.
    points=vertices[ConvexHull(vertices).vertices]
    return np.c_[points,np.ones(len(points))]


def parts_inside(bin_pose,part_poses,boundary_points,tolerance=0.,geometry=None):
    inverse=np.linalg.inv(transform(bin_pose[:3],bin_pose[3:]))
    for part in part_poses:
        local=(inverse@transform(part[:3],part[3:])@boundary_points.T).T[:,:3]
        low=np.array(geometry['cavity_low'] if geometry else [-.282,-.183,.015])
        high=np.array(geometry['cavity_high'] if geometry else [.282,.183,.223])
        if not (np.all(local >= low-tolerance) and np.all(local <= high+tolerance)):
            return False
    return True


def asset_profile(filename,family):
    from pxr import Usd,UsdGeom
    stage=Usd.Stage.Open(str(filename));cache=UsdGeom.XformCache();visual=[];cubes={}
    for prim in stage.Traverse():
        matrix=np.asarray(cache.GetLocalToWorldTransform(prim))
        if prim.IsA(UsdGeom.Mesh):
            vertices=np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            visual.extend((np.c_[vertices,np.ones(len(vertices))]@matrix)[:,:3])
        elif prim.IsA(UsdGeom.Cube):
            half=UsdGeom.Cube(prim).GetSizeAttr().Get()/2
            vertices=np.array([[x,y,z,1] for x in [-half,half] for y in [-half,half] for z in [-half,half]])
            values=(vertices@matrix)[:,:3];cubes[prim.GetName()]=(values.min(0),values.max(0))
    v=np.asarray(visual);c=np.array([b for pair in cubes.values() for b in pair]);low=c.min(0);high=c.max(0)
    if family=='original':
        cavity_low=[cubes['WallXneg'][1][0],cubes['WallYneg'][1][1],cubes['Base'][1][2]]
        cavity_high=[cubes['WallXpos'][0][0],cubes['WallYpos'][0][1],high[2]]
        axis=0;walls=[np.mean(cubes[key],axis=0)[axis] for key in ['WallXpos','WallXneg']]
    else:
        cavity_low=[cubes['Cube_02'][1][0],cubes['Cube_05'][1][1],cubes['Cube_03'][1][2]]
        cavity_high=[cubes['Cube_04'][0][0],cubes['Cube_06'][0][1],high[2]]
        axis=1;walls=[np.mean(cubes[key],axis=0)[axis] for key in ['Cube_06','Cube_05']]
    return {'asset':str(filename),'family':family,'low':low.tolist(),'high':high.tolist(),
        'visual_dimensions_m':(v.max(0)-v.min(0)).tolist(),'cavity_low':list(map(float,cavity_low)),
        'cavity_high':list(map(float,cavity_high)),'long_axis':axis,'wall_centers':list(map(float,walls))}
