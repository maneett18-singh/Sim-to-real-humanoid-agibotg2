"""Capture head 3D observations at measured poses; physics never advances in capture."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

p=argparse.ArgumentParser()
p.add_argument('--jobs',type=Path,required=True)
p.add_argument('--runtime',type=Path,required=True)
p.add_argument('--config',type=Path,required=True)
args=p.parse_args()
jobs=json.loads(args.jobs.read_text())
project=Path(__file__).resolve().parent
sys.path.insert(0,str(args.runtime));sys.path.insert(1,str(project))
import common
from sim_compat import preload_ruckig
preload_ruckig()
os.chdir(args.runtime)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'renderer':'RealTimePathTracing',
    'extra_args':['--/persistent/rtx/modes/rt2/enabled=true']})
app._carb_settings.set('/physics/cooking/ujitsoCollisionCooking',False)
app._carb_settings.set('/omni/replicator/asyncRendering',False)
app._carb_settings.set('/app/asyncRendering',False)
from isaacsim.core.utils import extensions
extensions.enable_extension('isaacsim.ros2.bridge')
saved=sys.modules.pop('coverage',None);sys.modules['coverage']=None
import numba
sys.modules.pop('coverage',None)
if saved is not None:sys.modules['coverage']=saved
from common.warp_compat import add_warp_torch_namespace
add_warp_torch_namespace()

def capture(job):
    import h5py
    import numpy as np
    import omni.physx
    import omni.replicator.core as rep
    from isaacsim.core.api import World
    from isaacsim.core.utils.types import ArticulationAction
    from project import save_json
    from sim_depth import make_point_cloud_sensor
    source=Path(job['source']);folder=Path(job['output'])
    sys.path.insert(0,str(source.parents[3]/'source/data_collection/synthetic_g2'))
    from collect import Collector
    from geometry import transform
    cfg=json.loads((folder/'config.json').read_text());sample=json.loads((folder/'sample.json').read_text())
    dp3_cfg=json.loads(args.config.read_text())
    # Only head rendering is needed; original camera products remain unchanged on disk.
    camera_names=dp3_cfg['point_cloud'].get('cameras',['head'])
    cfg['rendering']['cameras']={name:cfg['rendering']['cameras'][name] for name in camera_names}
    print('Initializing G2 Collector',flush=True)
    c=Collector(folder,cfg,sample,args.runtime,for_render=True)
    print('Collector ready; attaching head annotators',flush=True)
    c.world.set_block_on_render(True)
    sensor=make_point_cloud_sensor(c,dp3_cfg,folder)
    print('Warming head render',flush=True)
    for _ in range(6):c.world.render()
    rep.orchestrator.set_capture_on_play(False)
    started=time.monotonic();max_camera_error=0.;max_joint_error=0.;max_object_error=0.
    partial=folder/'point_cloud.partial.hdf5'
    with h5py.File(source/'motion.hdf5') as src,h5py.File(partial,'w') as dst:
        if not bool(src.attrs['success']):raise RuntimeError('Source physical demonstration failed')
        n=len(src['timestamp'])
        if src['joint_names'].asstr()[:].tolist()!=c.names:raise ValueError('Joint names differ')
        if src['part_names'].asstr()[:].tolist()!=c.part_names:raise ValueError('Part names differ')
        points=dst.create_dataset('point_cloud',(n,dp3_cfg['point_cloud']['num_points'],3),dtype='float32',compression='lzf')
        poses=dst.create_dataset('camera_pose',(n,7),dtype='float32')
        all_poses=dst.create_dataset('camera_poses',(n,len(camera_names),7),dtype='float32')
        dst.attrs['camera_names']=json.dumps(camera_names)
        dst.create_dataset('timestamp',data=src['timestamp'][:])
        for i in range(n):
            q=src['state/joint/position'][i];b=src['state/bin/pose'][i];parts=src['state/parts/pose'][i]
            c.robot.set_joint_positions(q);c.robot.set_joint_velocities(np.zeros(len(q)))
            c.robot.apply_action(ArticulationAction(joint_positions=q))
            c.bin.set_world_poses(positions=b[None,:3],orientations=b[None,3:]);c.bin.set_velocities(np.zeros((1,6)))
            c.parts.set_world_poses(positions=parts[:,:3],orientations=parts[:,3:]);c.parts.set_velocities(np.zeros((len(parts),6)))
            c.world.physics_sim_view.update_articulations_kinematic()
            omni.physx.get_physx_interface().update_transformations(True,True,False)
            rep.orchestrator.step(delta_time=0.,rt_subframes=1,pause_timeline=False)
            actual=c.camera_pose('head');poses[i]=actual
            all_poses[i]=np.array([c.camera_pose(name) for name in camera_names])
            for name in camera_names:
                measured=c.camera_pose(name);expected=src['state/camera/'+name+'/pose'][i]
                max_camera_error=max(max_camera_error,float(np.max(np.abs(transform(measured[:3],measured[3:])-transform(expected[:3],expected[3:])))))
            max_camera_error=max(max_camera_error,float(np.max(np.abs(transform(actual[:3],actual[3:])-transform(src['state/camera/head/pose'][i,:3],src['state/camera/head/pose'][i,3:])))))
            max_joint_error=max(max_joint_error,float(np.max(np.abs(c.robot.get_joint_positions()-q))))
            max_object_error=max(max_object_error,float(np.max(np.abs(c.bin_pose()[:3]-b[:3]))),float(np.max(np.abs(c.part_poses()[:,:3]-parts[:,:3]))))
            pc=sensor.read();points[i]=pc
            if i in [0,n//2,n-1]:sensor.snapshot(i,pc)
            if i%100==0:print(f"Episode {job['episode']}: {i}/{n} depth frames; {time.monotonic()-started:.1f}s",flush=True)
        if max_camera_error>1e-4 or max_joint_error>1e-4 or max_object_error>1e-4:raise RuntimeError('Replay poses differ from recording')
        dst.attrs['complete']=True
    partial.replace(folder/'point_cloud.hdf5')
    save_json(folder/'calibration.json',sensor.metadata())
    save_json(folder/'capture_result.json',{'frames':n,'seconds':time.monotonic()-started,
        'max_camera_matrix_error':max_camera_error,'max_joint_error_rad':max_joint_error,
        'max_object_error_m':max_object_error,'source':str(source),'complete':True})
    print(f"Completed depth capture episode {job['episode']}",flush=True)
    # Destroy annotators/views before opening the next saved stage in this process.
    if hasattr(sensor,'close'):sensor.close()
    else:sensor.camera.detach_annotator('pointcloud')
    c.world.stop();c.world.clear();World.clear_instance()
    import omni.usd
    omni.usd.get_context().new_stage()
    for _ in range(3):app.update()

try:
    for job in jobs:capture(job)
except BaseException:
    traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
app.close()
