"""Wait for the complete grouped batch, train, then run four reserved size tests.

This is separate from the already-running collector. It never trains a partial
export, changes collection settings, or uses the held-out scenes for training.
"""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import zarr
from project import ROOT,load_config,path,save_json

GENERATOR=ROOT.parent/'g2_idp3_data_generation'
CONFIG=ROOT/'config_grouped_100.yaml'
RUN='idp3_g2_grouped100_300epochs_v1'
STATUS=ROOT/'grouped_handoff_status.json'


def collection_ready(folder,cfg):
    """A valid partial Zarr is insufficient: all scenario/family quotas must pass."""
    summary_file=folder/'group_summary.json'
    if not summary_file.exists():return False,'Waiting for collection summary'
    summary=json.loads(summary_file.read_text())
    accepted=sum(g['accepted'] for g in summary['groups'])
    if not summary['complete']:
        exhausted=[f"{g['id']}/{family}" for g in summary['groups']
                   for family,stats in g['families'].items()
                   if stats['exhausted'] and stats['accepted']<stats['requested']]
        return False,f'{accepted}/100 accepted; exhausted quotas: {exhausted}'
    manifest=json.loads((folder/'manifest.json').read_text())
    expected=cfg['data']['num_episodes']
    if len(manifest['episodes'])!=expected:raise ValueError('Manifest count mismatch')
    for group in summary['groups']:
        if group['accepted']!=group['requested']:raise ValueError('Incomplete group')
        for stats in group['families'].values():
            if stats['accepted']!=stats['requested']:raise ValueError('Incomplete family')
    exported=path(cfg['data']['output'])
    if not (exported/'.zattrs').is_file():return False,'Waiting for final Zarr export'
    root=zarr.open(str(exported),mode='r')
    if not root.attrs.get('complete'):return False,'Waiting for final Zarr completion'
    sources=[str(folder/p) for p in manifest['episodes']]
    if root.attrs['source_episodes']!=sources or len(root['meta/episode_ends'])!=expected:
        return False,'Waiting for export matching the complete manifest'
    return True,f'{expected} accepted and exported episodes; all quotas met'


def prepare_tests(folder,run_name=RUN):
    # Both geometries are training families. Only these outer size bands are
    # deliberately out of distribution; pose/mass/starts/clutter stay in range.
    sys.path.append(str(GENERATOR))
    from configuration import sample_episode
    cfg=json.loads((folder/'config.json').read_text())
    profiles=json.loads((folder/'asset_profiles.json').read_text())
    definitions=json.loads((folder/'heldout_scenarios.json').read_text())
    if isinstance(definitions,dict):definitions=definitions['scenarios']
    manifest=json.loads((folder/'manifest.json').read_text())
    reference=str(folder/manifest['episodes'][0])
    destination=ROOT/'test_scenes'/run_name
    destination.mkdir(parents=True,exist_ok=True)
    scenes=[]
    for i,case in enumerate(definitions):
        test_cfg=copy.deepcopy(cfg)
        test_cfg['bin']['span_scale_range']=[case['span_scale']]*2
        test_cfg['bin']['height_scale_range']=[case['height_scale']]*2
        test_cfg['bin']['position_m'][:2]=[
            cfg['bin']['position_m'][j]+case['xy_offset_m'][j] for j in range(2)]
        test_cfg['bin']['xy_variation_m']=[0,0]
        test_cfg['bin']['yaw_variation_deg']=0
        # These fixed controls isolate the size/pose challenge. The 4 parts,
        # 1 kg mass and nominal arm/head pose are within training ranges.
        test_cfg['bin']['mass_range_kg']=[1.,1.]
        test_cfg['parts']['count']=[4,4]
        test_cfg['robot_start']['arm_variation_deg']=0
        test_cfg['robot_start']['head_variation_deg']=0
        identifier=f"outer_size_{i:02d}_{case['family']}"
        sample=sample_episode(test_cfg,case['seed'],case['family'],profiles[case['family']],identifier)
        sample['bin_yaw_deg']+=case['yaw_offset_deg']
        test_cfg['rendering']['cameras'].update({
            'wrist_left':['/G2/gripper_l_base_link/Left_Camera',640,528],
            'wrist_right':['/G2/gripper_r_base_link/Right_Camera',640,528]})
        record={'id':identifier,'definition':case,'scene_config':test_cfg,'sample':sample,
                'reference_episode':reference,'out_of_distribution':['span_scale','height_scale'],
                'controlled_parameters':{'empty_bin_mass_kg':1.,'part_count':4,
                    'arm_head_start':'nominal','depth_noise':'seeded training range',
                    'clutter':'seeded training range'},
                'dimensions_logical_m':[.594*case['span_scale'],.396,.22*case['height_scale']]}
        target=destination/f'{identifier}.json';save_json(target,record);scenes.append(target)
    return scenes


def run_stage(command,log):
    print('Running: '+' '.join(map(str,command)),flush=True)
    with log.open('a') as stream:
        subprocess.run(list(map(str,command)),cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--collection-extra-attempts',type=int,default=0,
                        help='Explicit additional total retry budget for unfinished quotas only')
    parser.add_argument('--collection-family-cap',type=int,default=200,
                        help='Per scenario/family cap for the explicitly requested retry pass')
    parser.add_argument('--recovery-planner',type=Path,help='Explicit planning profiles for unfinished quotas')
    args=parser.parse_args();cfg=load_config(CONFIG)
    if args.collection_extra_attempts<0 or args.collection_family_cap<1:
        parser.error('Retry budget must be nonnegative and family cap positive')
    folder=path(cfg['data']['output']).parent
    if args.check_only:
        print(collection_ready(folder,cfg));return
    # A second invocation cannot accidentally launch another trainer.
    lock=(ROOT/'grouped_handoff.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state={'status':'waiting','stage':'collection','pid':os.getpid(),
           'config':str(CONFIG),'run_name':RUN,'epochs':cfg['training']['epochs'],
           'max_steps':cfg['training'].get('max_steps'),'started_unix':time.time()}
    try:
        if args.collection_extra_attempts or args.recovery_planner:
            manifest=json.loads((folder/'manifest.json').read_text())
            if manifest.get('status')=='running':
                raise RuntimeError('Collection already running; wait before allocating another retry pass')
            ready,_=collection_ready(folder,cfg)
            if not ready:
                limit=max(manifest['max_attempts'],len(manifest['attempts']))+args.collection_extra_attempts
                cap=max(manifest.get('max_attempts_per_family',25),args.collection_family_cap)
                state.update(stage='collection_retry',status='running',
                             additional_attempt_budget=args.collection_extra_attempts,
                             total_attempt_limit=limit,family_attempt_cap=cap)
                save_json(STATUS,state)
                # Original quotas/seed/config remain identical. next_job skips
                # every completed scenario/family and resumes its stable seed
                # sequence for each missing quota, without overwriting episodes.
                command=[sys.executable,'-u',GENERATOR/'batch.py','--grouped','--resume',
                    '--seed',str(manifest['seed']),'--output',folder,
                    '--preview-every',str(manifest['preview_every']),
                    '--max-attempts',str(limit),'--max-attempts-per-family',str(cap)]
                if args.recovery_planner:
                    command+=['--recovery-planner',args.recovery_planner.resolve()]
                try:run_stage(command,ROOT/'logs'/f'{RUN}_collection_retry.log')
                except subprocess.CalledProcessError:
                    print('Requested retry pass ended incomplete; checking quotas.',flush=True)
                state.update(stage='collection',status='waiting')
        previous=None
        while True:
            ready,reason=collection_ready(folder,cfg)
            state.update(reason=reason,updated_unix=time.time());save_json(STATUS,state)
            if reason!=previous:print(reason,flush=True);previous=reason
            if ready:break
            collection_status=json.loads((GENERATOR/'grouped_pipeline_status.json').read_text())
            manifest=json.loads((folder/'manifest.json').read_text())
            # The first pass has a per-family cap of 25. If that leaves holes,
            # allocate its remaining global budget to those same quotas. No
            # distributions, safety thresholds or completed episodes change.
            if collection_status.get('status')!='running' and manifest.get('status')!='running':
                cap=manifest.get('max_attempts_per_family',25)
                if cap<100 and len(manifest['attempts'])<manifest['max_attempts']:
                    state.update(stage='collection_retry',status='running');save_json(STATUS,state)
                    command=[sys.executable,'-u',GENERATOR/'batch.py','--grouped','--resume',
                        '--seed',str(manifest['seed']),'--output',folder,
                        '--preview-every',str(manifest['preview_every']),
                        '--max-attempts',str(manifest['max_attempts']),
                        '--max-attempts-per-family','100']
                    try:run_stage(command,ROOT/'logs'/f'{RUN}_collection_retry.log')
                    except subprocess.CalledProcessError:
                        print('Retry pass incomplete; checking final quotas.',flush=True)
                    state.update(stage='collection',status='waiting');continue
                raise RuntimeError(f'Collection ended before all quotas were filled: {reason}. '
                                   'Training was not started on partial data.')
            time.sleep(30)
        # The final exporter has finished; allow the simulator to release GPU.
        pipeline=GENERATOR/'grouped_pipeline_status.json'
        while pipeline.exists() and json.loads(pipeline.read_text()).get('status')=='running':
            time.sleep(5)
        run_root=ROOT/'outputs'/RUN
        scenes=prepare_tests(folder)
        state.update(status='running',stage='training');save_json(STATUS,state)
        command=[sys.executable,'-u',ROOT/'train.py','--config',CONFIG,'--run-name',RUN]
        status_file=run_root/'status.json'
        done=status_file.exists() and json.loads(status_file.read_text()).get('status')=='complete'
        if done and json.loads((run_root/'configuration.json').read_text())!=cfg:
            raise ValueError('Completed run configuration differs from requested training')
        if not done:
            checkpoint=run_root/'last.pt'
            if checkpoint.exists():command+=['--resume',checkpoint]
            run_stage(command,ROOT/'logs'/f'{RUN}_train.log')
        state['stage']='physical_tests';save_json(STATUS,state)
        results=[]
        for scene in scenes:
            output=ROOT/'outputs/rollouts'/RUN/scene.stem
            if not (output/'video_checks.json').exists():
                if output.exists():
                    raise RuntimeError(f'Incomplete previous rollout preserved at {output}; inspect before retrying')
                run_stage([sys.executable,'-u',ROOT/'evaluate.py','--config',CONFIG,
                    '--run-name',RUN,'--generated-scene',scene,'--episode','0',
                    '--seconds','30','--output',output],ROOT/'logs'/f'{RUN}_tests.log')
            results.append({'scene':scene.stem,'output':str(output),
                            **json.loads((output/'result.json').read_text())})
        save_json(run_root/'physical_test_results.json',results)
        state.update(status='complete',stage='complete',results=str(run_root/'physical_test_results.json'))
        save_json(STATUS,state)
    except BaseException as error:
        state.update(status='failed',error=str(error));save_json(STATUS,state);raise


if __name__=='__main__':main()
