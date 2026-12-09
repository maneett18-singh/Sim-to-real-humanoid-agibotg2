"""Capture accepted measured states only; never simulate physics in replay."""
import json
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np
import h5py
from configuration import save_json
from geometry import transform


def lens_calibration(camera,stage):
    prim=stage.GetPrimAtPath(camera.prim_path);lens={}
    for attr in prim.GetAttributes():
        if str(attr.GetName()).startswith('omni:lensdistortion:'):
            value=attr.Get()
            if isinstance(value,(str,int,float,bool)):lens[str(attr.GetName())]=value
            elif value is not None and hasattr(value,'__iter__'):lens[str(attr.GetName())]=list(value)
    p='omni:lensdistortion:opencvPinhole:';width,height=camera.get_resolution()
    size=lens.get(p+'imageSize',[width,height]);sx,sy=width/size[0],height/size[1]
    return {'K':[[lens[p+'fx']*sx,0,lens[p+'cx']*sx],[0,lens[p+'fy']*sy,lens[p+'cy']*sy],[0,0,1]],
        'distortion':[lens.get(p+k,0.) for k in ['k1','k2','p1','p2','k3','k4','k5','k6','s1','s2','s3','s4']],
        'authored_lens':lens,'resolution':[width,height]}


def corrupt_depth_points(points,noise,rng):
    points=np.asarray(points,dtype=np.float32)
    points=points[np.isfinite(points).all(1)&(points[:,2]>0)]
    z=points[:,2];changed=z+rng.normal(0,noise['std_m'],len(z))
    quantum=noise['quantization_m']
    if quantum:changed=np.round(changed/quantum)*quantum
    points=points*(changed/z)[:,None]
    return points[(changed>0)&(rng.random(len(z))>=noise['dropout_fraction'])].astype(np.float32)


def capture_episode(c,folder,cfg,sample,preview):
    import omni.physx
    import omni.replicator.core as rep
    from isaacsim.core.utils.types import ArticulationAction
    from sim_depth import HeadPointCloud
    from point_cloud import sample_points
    folder=Path(folder);camera=c.cameras['head'];width,height=camera.get_resolution()
    camera._render_product.hydra_texture.set_updates_enabled(True)
    sensor=HeadPointCloud(c,dict(cfg,seed=sample['seed']),folder)
    encoder=None;encoding_write=0.;started=time.monotonic();max_pose_error=0.
    try:
        for _ in range(6):c.world.render()
        rep.orchestrator.set_capture_on_play(False)
        calibration=lens_calibration(camera,c.world.stage);calibration.update(sensor.metadata())
        save_json(folder/'camera_calibration.json',calibration)
        temporary=folder/'episode.partial.hdf5';shutil.copy2(folder/'motion.hdf5',temporary)
        if preview:
            encoder=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24',
                '-video_size',f'{width}x{height}','-framerate','30','-i','pipe:0','-an','-c:v','libx264','-threads','2',
                '-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/'head.mp4')],stdin=subprocess.PIPE)
        with h5py.File(folder/'motion.hdf5') as source,h5py.File(temporary,'r+') as target:
            assert source.attrs['success'];n=len(source['timestamp'])
            arrays={key:target.create_dataset('observation/'+key,(n,4096,3),dtype='float32',compression='lzf')
                    for key in ['point_cloud','point_cloud_clean']}
            for i in range(n):
                q=source['state/joint/position'][i];b=source['state/bin/pose'][i];parts=source['state/parts/pose'][i]
                c.robot.set_joint_positions(q);c.robot.set_joint_velocities(np.zeros(len(q)))
                c.robot.apply_action(ArticulationAction(joint_positions=q))
                c.bin.set_world_poses(positions=b[None,:3],orientations=b[None,3:]);c.bin.set_velocities(np.zeros((1,6)))
                c.parts.set_world_poses(positions=parts[:,:3],orientations=parts[:,3:]);c.parts.set_velocities(np.zeros((len(parts),6)))
                c.world.physics_sim_view.update_articulations_kinematic()
                omni.physx.get_physx_interface().update_transformations(True,True,False)
                rep.orchestrator.step(delta_time=0.,rt_subframes=1,pause_timeline=False)
                actual=np.vstack([c.bin_pose(),c.part_poses()]);expected=np.vstack([b,parts])
                error=max(float(np.max(np.abs(actual[:,:3]-expected[:,:3]))),float(np.max(np.abs(c.robot.get_joint_positions()-q))))
                error=max(error,float(np.max(np.abs(transform(*[c.camera_pose('head')[:3],c.camera_pose('head')[3:]])-
                    transform(source['state/camera/head/pose'][i,:3],source['state/camera/head/pose'][i,3:])))))
                for a,e in zip(actual,expected):error=max(error,float(np.max(np.abs(transform(a[:3],a[3:])-transform(e[:3],e[3:])))))
                max_pose_error=max(max_pose_error,error)
                raw=sensor.read_raw();rng=np.random.RandomState((sample['seed']+100003*i)%(2**32))
                clean=sample_points(raw,cfg['point_cloud'],rng)
                noisy=sample_points(corrupt_depth_points(raw,sample['depth_noise'],rng),cfg['point_cloud'],rng)
                if not np.isfinite(noisy).all():raise ValueError('Nonfinite point cloud')
                arrays['point_cloud'][i]=noisy;arrays['point_cloud_clean'][i]=clean
                if i in [0,n//2,n-1]:sensor.snapshot(i,clean)
                if encoder:
                    rgb=np.ascontiguousarray(camera.get_rgba()[:,:,:3],dtype=np.uint8)
                    t=time.monotonic();encoder.stdin.write(rgb.tobytes());encoding_write+=time.monotonic()-t
                if i%100==0:print(f'Head capture {i}/{n}; {time.monotonic()-started:.1f}s',flush=True)
            if max_pose_error>1e-4:raise RuntimeError(f'Replay pose error: {max_pose_error}')
            target.attrs.update(point_cloud_frame='camera_optical',point_cloud_units='metres',point_cloud_count=4096,complete=True)
        if encoder:
            t=time.monotonic();encoder.stdin.close()
            if encoder.wait(timeout=60):raise RuntimeError('Head preview encoder failed')
            encoding_write+=time.monotonic()-t;encoder=None
            decoded=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
                '-show_entries','stream=nb_read_frames','-of','json',str(folder/'head.mp4')],text=True))
            if int(decoded['streams'][0]['nb_read_frames'])!=n:raise RuntimeError('Incomplete preview video')
        temporary.replace(folder/'episode.hdf5')
        report={'success':True,'frames':n,'capture_seconds':time.monotonic()-started,
            'preview_io_and_finalize_seconds':encoding_write,'maximum_replay_error':max_pose_error,'preview':preview}
        save_json(folder/'capture_result.json',report);return report
    finally:
        if encoder:
            encoder.stdin.close();encoder.wait(timeout=60)
        camera.detach_annotator('pointcloud');camera.remove_distance_to_image_plane_from_frame()
        camera._render_product.hydra_texture.set_updates_enabled(False)
