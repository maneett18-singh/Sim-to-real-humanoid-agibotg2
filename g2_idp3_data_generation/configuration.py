"""Editable configuration, seeded scenes, and paths; no simulator imports."""
import copy
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import yaml

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parent/'genie_sim'
ARM_NAMES=[f'idx{21+i}_arm_l_joint{i+1}' for i in range(7)]+[f'idx{61+i}_arm_r_joint{i+1}' for i in range(7)]
HEAD_NAMES=[f'idx{11+i}_head_joint{i+1}' for i in range(3)]


def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def load_config(filename=None):
    cfg=yaml.safe_load(Path(filename or ROOT/'config.yaml').read_text())
    if cfg['bin']['families']!=['original','nvidia']:raise ValueError('Use original and nvidia families for this benchmark')
    for key in ['span_scale_range','height_scale_range']:
        lo,hi=cfg['bin'][key]
        if not .85<=lo<=hi<=1.15:raise ValueError(f'{key} overlaps the reserved outer-size test bands')
    if cfg['point_cloud']['num_points']!=4096 or cfg['rendering']['fps']!=30:raise ValueError('Keep 4096 points at 30 FPS')
    if cfg['bin']['mass_range_kg'][0]<=0:raise ValueError('Mass must be positive')
    return cfg


def config_hash(cfg):return hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()


def sample_episode(cfg,seed,family,profile,scenario_id=None):
    rng=random.Random(seed);uniform=lambda bounds:rng.uniform(*bounds)
    result={'seed':seed,'family':family,'baseline':False,'scenario_id':scenario_id or 'ungrouped',
            'approach_clearance_m':cfg['task']['approach_clearance_m']}
    initial=json.loads((REPO/cfg['task']['runtime']/'tasks/local/g2_cube_into_bin_smooth_20261107.json').read_text())['robot']['init_arm_pose']
    initial={key:float(value) for key,value in initial.items() if value is not None}
    for names,key in [(ARM_NAMES,'arm_variation_deg'),(HEAD_NAMES,'head_variation_deg')]:
        for name in names:initial[name]=float(initial[name]+np.deg2rad(rng.uniform(-cfg['robot_start'][key],cfg['robot_start'][key])))
    span=uniform(cfg['bin']['span_scale_range']);height=uniform(cfg['bin']['height_scale_range'])
    geom=copy.deepcopy(profile);target=np.array([.594*span,.396,.22*height])
    if family=='nvidia':target=target[[1,0,2]]
    scale=target/np.asarray(profile['visual_dimensions_m'])
    for key in ['low','high','cavity_low','cavity_high']:
        geom[key]=(np.asarray(profile[key])*scale).tolist()
    geom['scale']=scale.tolist();geom['dimensions']=(np.asarray(geom['high'])-geom['low']).tolist()
    axis=geom['long_axis'];geom['wall_centers']=[value*scale[axis] for value in profile['wall_centers']]
    logical=np.eye(4)
    if family=='nvidia':logical[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]]
    logical[:3,3]=[(geom['low'][i]+geom['high'][i])/2 for i in range(2)]+[geom['low'][2]]
    geom['native_from_logical']=logical.tolist()
    geom['logical_height']=geom['high'][2]-geom['low'][2]
    yaw=(0 if family=='nvidia' else 90)+rng.uniform(-cfg['bin']['yaw_variation_deg'],cfg['bin']['yaw_variation_deg'])
    position=[cfg['bin']['position_m'][i]+rng.uniform(-cfg['bin']['xy_variation_m'][i],cfg['bin']['xy_variation_m'][i]) for i in range(2)]
    position.append(cfg['appearance']['table_top_m']-geom['low'][2])
    result.update(initial_joints=initial,geometry=geom,bin_position_m=position,bin_yaw_deg=yaw,
        span_scale=span,height_scale=height,bin_mass_kg=uniform(cfg['bin']['mass_range_kg']))
    vertices=np.load(REPO/cfg['task']['runtime']/'assets/part_sim_m.npz')['vertices']
    # Place rotated convex projections with a conservative circular separation.
    # This is geometry-aware packing, not the old fixed eight-cell layout.
    count=rng.randint(*cfg['parts']['count']);positions=[];margin=.003
    low=np.asarray(geom['cavity_low']);high=np.asarray(geom['cavity_high'])
    for i in range(count):
        for _ in range(500):
            angle=rng.uniform(0,360);a=np.deg2rad(angle)
            r=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
            v=vertices@r.T;vlow=v.min(0);vhigh=v.max(0)
            a=low[:2]-vlow[:2]+margin;b=high[:2]-vhigh[:2]-margin
            if np.any(a>b):raise ValueError('Part does not fit the sampled cavity')
            xy=np.array([rng.uniform(a[j],b[j]) for j in range(2)])
            bounds=(xy+vlow[:2]-margin,xy+vhigh[:2]+margin)
            if any(np.all(bounds[0]<old['bounds'][1]) and np.all(bounds[1]>old['bounds'][0]) for old in positions):continue
            positions.append({'xy_m':xy.tolist(),'z_m':float(low[2]-vlow[2]+.003),'yaw_deg':angle,'bounds':bounds});break
        else:raise ValueError(f'Could not place {count} non-overlapping CAD parts in cavity')
    result['parts']=[{k:v for k,v in p.items() if k!='bounds'} for p in positions]
    result.update(bin_color=[.05,.35,.5],bin_roughness=.5,table_size_m=[1.2,1.2,.05],
        table_style='four_legs',table_surface='laminate',floor_color=[.2,.2,.2],wall_color=[.6,.6,.6],
        hdri_id=None,dome_rotation_deg=0.,dome_intensity=500.,area_intensity=1200.,temperature_k=5000.,light_rotation_deg=[-35,0,0])
    result['depth_noise']={'std_m':uniform(cfg['depth_noise']['std_m']),
        'dropout_fraction':uniform(cfg['depth_noise']['dropout_fraction']),
        'quantization_m':cfg['depth_noise']['quantization_m']}
    # Clutter must remain beyond the bin's expanded footprint, in the camera's
    # forward table region. The planner still checks all clutter collisions.
    obstacle_size=cfg['clutter']['size_m'];clutter=[]
    radius=float(np.linalg.norm(np.asarray(geom['dimensions'])[:2])/2)+cfg['clutter']['clearance_m']
    for _ in range(rng.randint(*cfg['clutter']['count'])):
        for _ in range(100):
            size=[uniform(obstacle_size) for _ in range(3)]
            xy=np.array([rng.uniform(.25,.55),rng.uniform(-.48,.48)])
            if np.linalg.norm(xy-np.asarray(position[:2]))<radius+np.linalg.norm(size[:2])/2:continue
            if any(np.linalg.norm(xy-np.array(o['position'][:2]))<.2 for o in clutter):continue
            clutter.append({'position':xy.tolist()+[cfg['appearance']['table_top_m']+size[2]/2],'dims':size});break
    result['clutter']=clutter
    return result


def heldout_scenarios(seed):
    return [{'family':family,'span_scale':span,'height_scale':height,'seed':seed+1000000+i,
             'xy_offset_m':[.05*(-1 if i%2 else 1),.04*(-1 if i<2 else 1)],'yaw_offset_deg':[-10,10,-8,8][i]}
        for i,(family,span,height) in enumerate([('original',.825,.825),('original',1.175,1.175),('nvidia',.825,1.175),('nvidia',1.175,.825)])]
