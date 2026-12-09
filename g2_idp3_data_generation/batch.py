"""Host launcher: immutable inputs, one simulator process, honest timing and resume."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
from configuration import ROOT,REPO,load_config,save_json,config_hash,heldout_scenarios,sample_episode
from geometry import asset_profile
from scenarios import validate_groups,write_summary,recover_episodes,next_job,effective_config


def main():
    p=argparse.ArgumentParser();p.add_argument('--num-demos',type=int)
    p.add_argument('--grouped',action='store_true',help='Collect each configured scenario/family quota')
    p.add_argument('--seed',type=int,default=42);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path);p.add_argument('--resume',action='store_true')
    p.add_argument('--dry-run',action='store_true');p.add_argument('--max-attempts',type=int)
    p.add_argument('--max-attempts-per-family',type=int,
                   help='Grouped retry cap per scenario/family; default 25, resume may increase it')
    p.add_argument('--recovery-planner',type=Path,help='Explicit planner profiles for unfinished quotas')
    p.add_argument('--preview-every',type=int,default=1);args=p.parse_args()
    if args.seed<0 or args.preview_every<0:p.error('Invalid counts or seed')
    if args.max_attempts is not None and args.max_attempts<1:p.error('--max-attempts must be positive')
    if args.max_attempts_per_family is not None and (args.max_attempts_per_family<1 or not args.grouped):
        p.error('--max-attempts-per-family must be positive and requires --grouped')
    cfg=load_config(args.config)
    if args.grouped:
        total=validate_groups(cfg)
        if args.num_demos is not None and args.num_demos!=total:p.error('--num-demos conflicts with scenario-group quotas')
        args.num_demos=total
    else:
        cfg.pop('scenario_groups',None)
        if args.num_demos is None or args.num_demos<1:p.error('Ungrouped mode requires positive --num-demos')
    output=args.output.resolve();limit=args.max_attempts or (50*len(cfg['scenario_groups']) if args.grouped else 5*args.num_demos)
    runtime_source=REPO/cfg['task']['runtime']
    original=runtime_source/'assets/bin.usdc';nvidia=(ROOT/cfg['paths']['nvidia']).resolve()
    source_list=json.loads((nvidia.parent/'sources.json').read_text())
    for item in source_list['files']:
        path=ROOT.parent/'g2_act_training'/item['path']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:raise ValueError(f'Asset hash changed: {path}')
    profiles={'original':asset_profile(original,'original'),'nvidia':asset_profile(nvidia,'nvidia')}
    if args.dry_run:
        examples=[];preview_manifest={'seed':args.seed,'attempts':[]}
        for i,family in enumerate(['original','nvidia']):
            if args.grouped:
                group,family,example_seed=next_job(cfg,preview_manifest)
                examples.append(sample_episode(effective_config(cfg,group),example_seed,family,profiles[family],group['id']))
                preview_manifest['attempts'].append({'scenario_id':group['id'],'family':family,'seed':example_seed,'status':'accepted'})
            else:examples.append(sample_episode(cfg,args.seed+i,family,profiles[family]))
        print(json.dumps({'num_demos':args.num_demos,'maximum_attempts':limit,'output':str(output),
            'grouped':args.grouped,'groups':cfg.get('scenario_groups',[]),
            'samples':examples},indent=2));return
    if output.exists() and not args.resume:p.error('Output exists; use --resume or a new output')
    if args.resume and not (output/'manifest.json').is_file():p.error('--resume requires manifest.json')
    output.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    with (output/'.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:p.error('Another generator is writing this output directory')
        if shutil.disk_usage(output).free<10e9+args.num_demos*200e6:raise RuntimeError('Need estimated dataset space plus 10 GB reserve')
        manifest_path=output/'manifest.json'
        if manifest_path.exists():
            manifest=json.loads(manifest_path.read_text())
            if manifest['config_sha256']!=config_hash(cfg) or manifest['seed']!=args.seed or manifest['num_demos']!=args.num_demos or manifest['preview_every']!=args.preview_every or manifest.get('grouped',False)!=args.grouped:
                p.error('Resume needs identical configuration, seed, count and preview frequency')
            recover_episodes(output,manifest)
            for attempt in manifest['attempts']:
                if attempt['status']=='running':attempt.update(status='rejected',reason='Interrupted prior attempt; sampled seed preserved')
        else:
            manifest={'schema':'g2_idp3_batch_v1','num_demos':args.num_demos,'max_attempts':limit,'seed':args.seed,
                'grouped':args.grouped,'attempts_per_success':5,
                'max_attempts_per_family':25,
                'preview_every':args.preview_every,'config_sha256':config_hash(cfg),'attempts':[],'episodes':[],
                'created_unix':time.time(),'status':'running','prior_session_seconds':0.}
        if args.max_attempts_per_family is not None:
            previous=manifest['max_attempts_per_family']
            if args.max_attempts_per_family<previous:p.error('Resume cannot lower the existing family attempt cap')
            if args.max_attempts_per_family!=previous:
                manifest.setdefault('retry_budget_changes',[]).append({
                    'unix':time.time(),'old_cap':previous,'new_cap':args.max_attempts_per_family,
                    'global_limit':limit,'accepted_before':len(manifest['episodes'])})
            manifest['max_attempts_per_family']=args.max_attempts_per_family
        if args.recovery_planner is not None:
            import yaml
            settings=yaml.safe_load(args.recovery_planner.read_text())
            if settings.get('version')!='full_path_preflight_v1':p.error('Unsupported recovery planner version')
            manifest['recovery_planner']={'path':str(args.recovery_planner.resolve()),
                'sha256':hashlib.sha256(args.recovery_planner.read_bytes()).hexdigest(),'settings':settings,
                'enabled_after_attempt':len(manifest['attempts']),'existing_successes':len(manifest['episodes'])}
        manifest['status']='running';manifest['max_attempts']=limit;save_json(manifest_path,manifest)
        if args.grouped:write_summary(output,cfg,manifest)
        save_json(output/'config.json',cfg);save_json(output/'asset_profiles.json',profiles)
        save_json(output/'heldout_scenarios.json',heldout_scenarios(args.seed))
        save_json(output/'provenance.json',{'inputs':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in [original,nvidia]},
            'implementation':{path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in ROOT.glob('*.py')},
            'runtime_source':str(runtime_source),'nvidia_asset_sources':str(nvidia.parent/'sources.json')})
        runtime=output/'runtime'
        if not runtime.exists():
            shutil.copytree(runtime_source,runtime,ignore=shutil.ignore_patterns('__pycache__','logs','recording_data','saved_task'))
            (runtime/'common/__init__.py').write_text('"""Explicit runtime namespace."""\n')
        home=output/'worker_home';home.mkdir(exist_ok=True)
        container=f'g2-idp3-generator-{os.getpid()}'
        assets=(REPO/cfg['task']['assets_root']).resolve()
        command=['docker','run','--rm','--name',container,'--gpus','all','--network','host','--shm-size','2g',
            '--user',f'{os.getuid()}:{os.getgid()}','-e','NVIDIA_DRIVER_CAPABILITIES=all','-e','HOME=/home/administrator',
            '-e','SIM_REPO_ROOT=/geniesim/main/data_collection','-e','SIM_ASSETS=/geniesim_assets',
            '-v',f'{ROOT.parent}:{ROOT.parent}:ro','-v',f'{output}:{output}:rw',
            '-v',f'{runtime}:/geniesim/main/data_collection:rw','-v',f'{assets}:/geniesim_assets:ro',
            '-v',f'{home}:/home/administrator:rw','-v','/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin:ro',
            '--entrypoint','/bin/bash',cfg['task']['image'],str(ROOT/'scripts/worker.sh'),str(ROOT/'worker.py'),'--output',str(output)]
        code=0
        if len(manifest['episodes'])<args.num_demos:
            print(f'Generating {args.num_demos} successes; progress: {manifest_path}; log: {output/"worker.log"}',flush=True)
            try:
                with (output/'worker.log').open('a') as log:code=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT).returncode
            except KeyboardInterrupt:
                subprocess.run(['docker','stop','--time','10',container],capture_output=True);raise
        manifest=json.loads(manifest_path.read_text());export_seconds=0.
        if manifest['episodes']:
            from export import export_dataset
            t=time.monotonic();export_dataset(output,manifest['episodes']);export_seconds=time.monotonic()-t
        total=time.monotonic()-started
        prior=manifest.get('prior_session_seconds',0.);manifest['prior_session_seconds']=prior+total
        success=len(manifest['episodes'])==args.num_demos and code==0
        if args.grouped:
            grouped_report=write_summary(output,cfg,manifest,include_bytes=True)
            success=success and grouped_report['complete']
        manifest['status']='complete' if success else ('failed' if manifest.get('status')=='running' else manifest.get('status','failed'))
        save_json(manifest_path,manifest)
        attempts=manifest['attempts'];accepted=[a for a in attempts if a['status']=='accepted']
        report={'success':success,'successful_demos':len(accepted),'requested_demos':args.num_demos,
            'family_counts':dict(Counter(a['family'] for a in accepted)),'attempts':len(attempts),
            'rejections':dict(Counter(a.get('reason','unknown') for a in attempts if a['status']=='rejected')),
            'total_wall_seconds':prior+total,'export_seconds_this_session':export_seconds,
            'worker_seconds':manifest.get('worker_seconds'),
            'episode_seconds':[a.get('total_seconds') for a in accepted],
            'planning_seconds':sum(a.get('planning_seconds',0.) for a in attempts),
            'simulation_seconds':sum(a.get('simulation_seconds',0.) for a in attempts),
            'capture_seconds':sum(a.get('capture',{}).get('capture_seconds',0.) for a in attempts),
            'preview_io_and_finalize_seconds':sum(a.get('capture',{}).get('preview_io_and_finalize_seconds',0.) for a in attempts),
            'startup_teardown_and_other_seconds':total-export_seconds-sum(a.get('total_seconds',0.) for a in attempts),
            'seconds_per_success_including_failures':(prior+total)/len(accepted) if accepted else None,
            'bytes':sum(f.stat().st_size for f in output.rglob('*') if f.is_file()),
            'note':'No speedup ratio claimed against the different three-camera path-traced workload.'}
        save_json(output/'benchmark.json',report);print(json.dumps(report,indent=2),flush=True)
        if not success:raise SystemExit(1)


if __name__=='__main__':main()
