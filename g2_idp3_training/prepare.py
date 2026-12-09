"""Resume depth capture, verify alignment, and export compact native DP3 Zarr data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import h5py
import numpy as np
import pyarrow.parquet as pq
import zarr
from numcodecs import Blosc
from project import ROOT,load_config,path,save_json,UPSTREAM_REVISION

def signature(cfg):
    return hashlib.sha256(json.dumps({'data':cfg['data'],'point_cloud':cfg['point_cloud'],'sampling_seed':cfg['seed']},sort_keys=True).encode()).hexdigest()

def docker_command(cfg,folder,runtime,worker,arguments):
    scene_cfg=json.loads((folder/'config.json').read_text())
    genie=path('../genie_sim');assets=(genie/scene_cfg['task']['assets_root']).resolve()
    home=ROOT/'datasets/worker_home';home.mkdir(parents=True,exist_ok=True)
    return ['docker','run','--rm','--gpus','all','--network','host','--shm-size','2g','--ulimit','nofile=65536:65536',
        '--user',f'{os.getuid()}:{os.getgid()}',
        '-e','NVIDIA_DRIVER_CAPABILITIES=all','-e','HOME=/home/administrator',
        '-e','SIM_REPO_ROOT=/geniesim/main/data_collection','-e','SIM_ASSETS=/geniesim_assets',
        '-v',f'{ROOT.parent}:{ROOT.parent}:ro','-v',f'{ROOT}:{ROOT}:rw',
        '-v',f'{runtime}:/geniesim/main/data_collection:rw',
        '-v',f'{assets}:/geniesim_assets:ro','-v',f'{home}:/home/administrator:rw',
        '-v','/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin:ro',
        '--entrypoint','/bin/bash',scene_cfg['task']['image'],
        str(ROOT/'scripts/sim_worker.sh'),str(ROOT/worker),*map(str,arguments)]

def copy_scene(source,folder):
    folder.mkdir(parents=True,exist_ok=True)
    for name in ['config.json','sample.json','scene.usda','obstacles.json','initial_state.json']:
        if not (folder/name).exists():shutil.copy2(source/name,folder/name)

def prepare(args):
    cfg=load_config(args.config);capture=path(cfg['data']['capture']);capture.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(path(cfg['data']['act_manifest']).read_text())
    if manifest['status']!='complete':raise ValueError('ACT source manifest is incomplete')
    expected_validation=[i for i in manifest['validation_episodes'] if i<cfg['data']['num_episodes']]
    if expected_validation!=cfg['data']['validation_episodes']:raise ValueError('Selected held-out episodes must match the ACT split')
    sources=[Path(s) for s in manifest['source_episodes'][:cfg['data']['num_episodes']]]
    if len(sources)!=cfg['data']['num_episodes']:raise ValueError('Missing requested source episodes')
    sig=signature(cfg);signature_file=capture/'signature.json'
    if signature_file.exists() and json.loads(signature_file.read_text())['sha256']!=sig:
        previous=json.loads(signature_file.read_text())['config']
        # A subset/export change can reuse identical sensor captures. Changes to
        # geometry or source data require a separate capture directory.
        if previous['seed']!=cfg['seed'] or previous['point_cloud']!=cfg['point_cloud'] or any(previous['data'][key]!=cfg['data'][key]
                for key in ['act_manifest','lerobot_source','fps']):
            raise ValueError('Capture geometry/source changed; choose a new data.capture AND data.output')
    save_json(signature_file,{'sha256':sig,'config':cfg,'upstream_revision':UPSTREAM_REVISION})
    runtime=capture/'runtime'
    if not runtime.exists():
        shutil.copytree(sources[0].parents[1]/'runtime',runtime,
            ignore=shutil.ignore_patterns('__pycache__','logs','recording_data','saved_task'))
        (runtime/'common/__init__.py').write_text('"""Genie runtime compatibility namespace."""\n')
    total_frames=0
    for source in sources:
        with h5py.File(source/'motion.hdf5') as h:total_frames+=len(h['timestamp'])
    estimate=total_frames*cfg['point_cloud']['num_points']*3*4*2.5
    reserve=cfg['training']['reserve_disk_gb']*1e9
    if shutil.disk_usage(ROOT).free<estimate+reserve:raise OSError('Insufficient storage: point-cloud estimate plus 10 GB reserve')
    jobs=[]
    selected=range(1) if args.pilot else range(len(sources))
    for i in selected:
        folder=capture/f'episode_{i:06d}';copy_scene(sources[i],folder)
        done=folder/'capture_result.json'
        if done.exists():
            result=json.loads(done.read_text())
            if Path(result['source'])!=sources[i]:raise ValueError('Completed capture belongs to a different source episode')
            with h5py.File(folder/'point_cloud.hdf5') as h:
                if h.attrs.get('complete',False) and len(h['point_cloud'])==result['frames']:continue
        jobs.append({'episode':i,'source':str(sources[i]),'output':str(folder)})
    if jobs:
        jobs_file=capture/('pilot_jobs.json' if args.pilot else 'jobs.json');save_json(jobs_file,jobs)
        config_file=capture/'dp3_config.json';save_json(config_file,cfg)
        command=docker_command(cfg,Path(jobs[0]['output']),runtime,'capture_worker.py',
            ['--jobs',jobs_file,'--runtime',runtime,'--config',config_file])
        log=capture/('pilot.log' if args.pilot else 'capture.log')
        print(f"Capturing {len(jobs)} episodes; log: {log}",flush=True)
        started=time.monotonic()
        with log.open('a') as stream:subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)
        print(f'Capture finished in {time.monotonic()-started:.1f}s',flush=True)
    pilot=json.loads((capture/'episode_000000/capture_result.json').read_text())
    size=(capture/'episode_000000/point_cloud.hdf5').stat().st_size
    save_json(capture/'pilot_estimates.json',{'total_frames':total_frames,
        'estimated_capture_seconds':pilot['seconds']/pilot['frames']*total_frames,
        'estimated_capture_and_zarr_bytes':size/pilot['frames']*total_frames*2,
        'free_disk_bytes':shutil.disk_usage(ROOT).free,'reserve_bytes':reserve})
    if args.pilot:
        print(json.dumps(json.loads((capture/'pilot_estimates.json').read_text()),indent=2));return
    export(cfg,sources,capture,sig)

def export(cfg,sources,capture,sig):
    output=path(cfg['data']['output'])
    if output.exists():
        r=zarr.open(str(output),mode='r')
        if r.attrs.get('complete') and r.attrs.get('signature')==sig:
            print('Dataset already complete:',output);return
        raise FileExistsError('Existing incompatible/incomplete Zarr; choose a new output')
    source=path(cfg['data']['lerobot_source']);info=json.loads((source/'meta/info.json').read_text())
    chunks=[];ends=[];count=0
    for i,s in enumerate(sources):
        with h5py.File(capture/f'episode_{i:06d}/point_cloud.hdf5') as h:
            n=len(h['timestamp']);count+=n;ends.append(count);chunks.append(n)
    temporary=output.with_name(output.name+'.partial')
    r=zarr.open(str(temporary),mode='w');compressor=Blosc(cname='zstd',clevel=3,shuffle=Blosc.BITSHUFFLE)
    for name,shape in [('point_cloud',(count,cfg['point_cloud']['num_points'],3)),('state',(count,16)),('action',(count,16)),('camera_pose',(count,7)),('timestamp',(count,))]:
        r.create_dataset('data/'+name,shape=shape,chunks=(min(64,count),*shape[1:]),dtype='float32' if name!='timestamp' else 'float64',compressor=compressor)
    r.create_dataset('meta/episode_ends',data=np.array(ends,dtype=np.int64))
    camera_names=cfg['point_cloud'].get('cameras',['head'])
    if len(camera_names)>1:
        r.create_dataset('data/camera_poses',shape=(count,len(camera_names),7),chunks=(64,len(camera_names),7),dtype='float32',compressor=compressor)
        r.attrs['camera_names']=camera_names
    offset=0
    for i,n in enumerate(chunks):
        parquet=source/info['data_path'].format(episode_chunk=i//info['chunks_size'],episode_index=i)
        table=pq.read_table(parquet)
        state=np.array(table['observation.state'].to_pylist(),dtype=np.float32)
        action=np.array(table['action'].to_pylist(),dtype=np.float32)
        if len(state)!=n or state.shape!=(n,16) or action.shape!=(n,16):raise ValueError('State/action count mismatch')
        sl=slice(offset,offset+n)
        with h5py.File(capture/f'episode_{i:06d}/point_cloud.hdf5') as h,h5py.File(sources[i]/'motion.hdf5') as original:
            joint_names=original['joint_names'].asstr()[:].tolist()
            arm_indices=[joint_names.index(name) for name in original['arm_joint_names'].asstr()[:]]
            expected_state=original['state/joint/position'][:][:,arm_indices]
            expected_action=original['action/arm_position'][:][np.minimum(np.arange(n)+1,n-1)]
            if not np.allclose(state[:,:14],expected_state,atol=1e-5):raise ValueError('LeRobot/scene arm-state mapping differs')
            if not np.allclose(action[:,:14],expected_action,atol=1e-5):raise ValueError('Next-command action alignment differs')
            timestamps=h['timestamp'][:]
            if not np.allclose(np.diff(timestamps),1/30,atol=1e-5):raise ValueError('Timestamp discontinuity')
            if not np.allclose(timestamps,original['timestamp'][:],atol=1e-7):raise ValueError('Replay timestamp mismatch')
            for key in ['point_cloud','camera_pose','timestamp']+(['camera_poses'] if len(camera_names)>1 else []):
                values=h[key][:]
                if not np.isfinite(values).all():raise ValueError(f'Nonfinite {key}')
                r['data/'+key][sl]=values
        if not np.isfinite(state).all() or not np.isfinite(action).all():raise ValueError('Nonfinite state/actions')
        r['data/state'][sl]=state;r['data/action'][sl]=action;offset+=n
    r.attrs.update({'complete':True,'signature':sig,'fps':30,'validation_episodes':cfg['data']['validation_episodes'],
        'source_episodes':[str(s) for s in sources],'action_offset_frames':1,
        'action_order':'left arm 7, right arm 7, left gripper, right gripper',
        'action_semantics':'absolute radians; gripper 0 closed, 1 open',
        'point_cloud_frame':'camera optical, xyz metres','config':cfg})
    temporary.rename(output)
    save_json(output.parent/'preparation.json',dict(r.attrs))
    print(f'Prepared {len(sources)} episodes, {count} frames: {output}',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config');p.add_argument('--pilot',action='store_true')
    prepare(p.parse_args())
