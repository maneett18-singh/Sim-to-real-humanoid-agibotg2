"""Prepare an unseen NVIDIA KLT-bin scene. No policy/grasp targets are changed."""
import hashlib
import json
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom, UsdLux, UsdPhysics, Gf
from project import ROOT, save_json


def geometry_bounds(stage):
    cache = UsdGeom.XformCache()
    visual_points, collision_points, cubes = [], [], {}
    for prim in stage.Traverse():
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
        if prim.IsA(UsdGeom.Mesh):
            vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            if len(vertices):
                visual_points.extend((np.c_[vertices,np.ones(len(vertices))]@matrix)[:,:3])
        elif prim.IsA(UsdGeom.Cube):
            # NVIDIA's cubes have stale extent attributes. Physics uses size
            # and xform, so compute bounds from those, not cached USD extents.
            half = float(UsdGeom.Cube(prim).GetSizeAttr().Get())/2
            vertices = np.array([[x,y,z,1] for x in [-half,half] for y in [-half,half] for z in [-half,half]])
            points = (vertices@matrix)[:,:3]
            cubes[prim.GetName()] = [points.min(0),points.max(0)]
            collision_points.extend(points)
    visual, collision = np.array(visual_points), np.array(collision_points)
    return visual.min(0),visual.max(0),collision.min(0),collision.max(0),cubes


def prepare_nvidia_scene(output, match_training_size=False, width_scale=1.0):
    if not np.isfinite(width_scale) or width_scale<=0:
        raise ValueError('Bin width scale must be finite and positive')
    if width_scale!=1.0 and not match_training_size:
        raise ValueError('Width variation requires training-size matching')
    asset = ROOT.parent/'g2_act_training/assets/nvidia_klt/small_KLT.usd'
    if not (asset.parent/'sources.json').is_file():
        raise FileNotFoundError('Run download_nvidia_bin.py before the novel-bin test')
    for item in json.loads((asset.parent/'sources.json').read_text())['files']:
        cached = ROOT.parent/'g2_act_training'/item['path']
        if not cached.is_file() or hashlib.sha256(cached.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Missing or changed NVIDIA asset dependency: '+str(cached))
    asset_stage = Usd.Stage.Open(str(asset))
    low, high, collision_low, collision_high, cubes = geometry_bounds(asset_stage)
    # Named native wall/floor primitives define the usable interior, not the
    # larger dimensions of the training CAD bin. Coordinates are bin-local.
    cavity_low = np.array([cubes['Cube_02'][1][0],cubes['Cube_05'][1][1],cubes['Cube_03'][1][2]])
    cavity_high = np.array([cubes['Cube_04'][0][0],cubes['Cube_06'][0][1],collision_high[2]])
    cfg = json.loads((output/'config.json').read_text())
    initial = json.loads((output/'initial_state.json').read_text())
    training_dimensions = np.array([.594,.396,.22]) # long / short / height, metres
    # The CAD bin's long axis is X, while NVIDIA's long axis is Y. Scale
    # NVIDIA in its own axes, then preserve the source bin's slight yaw offset.
    target_dimensions = training_dimensions[[1,0,2]]
    # Width here means the span between the hands (NVIDIA's local Y axis).
    target_dimensions[1] *= width_scale
    scale = target_dimensions/(high-low) if match_training_size else np.ones(3)
    part_scale=scale.copy()
    if match_training_size:part_scale[1]/=width_scale # keep matched-size part layout
    collision_low = collision_low*scale; collision_high = collision_high*scale
    cavity_low = cavity_low*scale; cavity_high = cavity_high*scale
    yaw = np.deg2rad(json.loads((output/'sample.json').read_text())['bin_yaw_deg']-90) if match_training_size else 0.
    quaternion_bin = [float(np.cos(yaw/2)),0.,0.,float(np.sin(yaw/2))]
    rotation = np.array([[np.cos(yaw),-np.sin(yaw),0.],[np.sin(yaw),np.cos(yaw),0.],[0.,0.,1.]])
    stage = Usd.Stage.Open(str(output/'scene.usda'))
    stage.RemovePrim('/World/LoadedBin')
    bin_prim = UsdGeom.Xform.Define(stage,'/World/LoadedBin')
    bin_prim.GetPrim().GetReferences().AddReference(str(asset))
    xy = initial['bin_pose'][:2]
    position = np.array([*xy,cfg['appearance']['table_top_m']-collision_low[2]])
    xform = UsdGeom.Xformable(bin_prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*position))
    # Native KLT long axis is +Y (the training bin used +X rotated by 90 deg).
    xform.AddOrientOp().Set(Gf.Quatf(*quaternion_bin))
    if match_training_size:xform.AddScaleOp().Set(Gf.Vec3f(*scale))
    for prim in Usd.PrimRange(bin_prim.GetPrim()):
        if prim.IsA(UsdLux.DomeLight):
            prim.SetActive(False)  # Prop's embedded demo light is not a scene light.
    count = len(initial['part_poses'])
    placements=[]
    # The original CAD part is 9.25x7.25cm. Rotate it by 90deg, use a 2x2
    # grid, and stack extra layers. This retains the source episode's part count
    # while placing them inside the smaller, genuinely different bin.
    for i in range(count):
        column,row = i%2,(i//2)%2
        layer = i//4
        local = np.array([[-.039,.039][column]*part_scale[0],[-.05,.05][row]*part_scale[1],cavity_low[2]+.002+layer*.008])
        world = position+rotation@local
        angle = np.pi/2+yaw
        quaternion = [float(np.cos(angle/2)),0.,0.,float(np.sin(angle/2))]
        placements.append(world.tolist()+quaternion)
        part = UsdGeom.Xformable(stage.GetPrimAtPath(f'/World/Parts/Part_{i:02d}'))
        part.ClearXformOpOrder()
        part.AddTranslateOp().Set(Gf.Vec3d(*world))
        part.AddOrientOp().Set(Gf.Quatf(*quaternion))
    initial['bin_pose'] = position.tolist()+quaternion_bin
    initial['part_poses'] = placements
    stage.GetRootLayer().Save()
    save_json(output/'initial_state.json',initial)
    mass = UsdPhysics.MassAPI(asset_stage.GetDefaultPrim()).GetMassAttr().Get()
    report = {'name':f'NVIDIA KLT ({width_scale:g}x training hand span)' if match_training_size else 'NVIDIA small KLT (native size)', 'asset':str(asset),
        'scene_variant':('nvidia-klt-matched' if width_scale==1.0 else 'nvidia-klt-width-varied') if match_training_size else 'nvidia-klt',
        'width_multiplier':width_scale,
        'width_axis':'NVIDIA local Y: span between hands; original 0.594 m',
        'asset_sha256':hashlib.sha256(asset.read_bytes()).hexdigest(),
        'asset_sources':str(asset.parent/'sources.json'), 'native_scale':[1.,1.,1.],
        'applied_scale':scale.tolist(),
        'native_visual_dimensions_m':(high-low).tolist(),
        'visual_dimensions_m':((high-low)*scale).tolist(),
        'collision_dimensions_m':(collision_high-collision_low).tolist(),
        'training_bin_dimensions_m':[.594,.396,.22], 'mass_kg':float(mass),
        'bin_initial_pose':initial['bin_pose'], 'cavity_low_m':cavity_low.tolist(),
        'cavity_high_m':cavity_high.tolist(), 'part_count':count,
        'settle_physics_steps':120, 'new_asset_not_in_training':True,
        'changes':['NVIDIA bin geometry/materials/colliders/mass',
                   'new part layout inside bin', 'bin origin and long-axis alignment']+
                  (['scale visual geometry and colliders to requested dimensions'] if match_training_size else []),
        'unchanged':['iDP3 weights and normalizer','robot base and joints','camera mounts/lenses',
                     'scene table/background/lighting','30Hz policy control and command limits'],
        'physics':'native asset rigid body and compound cube colliders; no attachment or kinematic parenting'}
    save_json(output/'novel_scene.json',report)
    return report
