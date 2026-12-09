"""Run the same four reserved-size physical scenes for an immutable checkpoint."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from project import ROOT,load_config,path,save_json
from grouped_handoff import prepare_tests


def run(args):
    cfg=load_config(args.config)
    folder=path(cfg['data']['output']).parent
    if args.scene_dir:
        scenes=sorted(args.scene_dir.resolve().glob('*.json'))
        if not scenes:
            raise ValueError(f'No scene definitions in {args.scene_dir}')
        output=args.output.resolve()
        generalization='in-distribution rollouts on selected training scenes'
    else:
        scenes=prepare_tests(folder,args.run_name)
        output=ROOT/'outputs/rollouts'/args.run_name/f'epoch_{args.epoch:04d}'
        generalization='unseen sizes of training bin families; fixed scenes at every epoch'
    output.mkdir(parents=True,exist_ok=True)
    report={'epoch':args.epoch,'optimizer_step':args.step,'checkpoint':str(Path(args.checkpoint).resolve()),
            'status':'evaluating','expected_scenes':len(scenes),'started_unix':time.time(),
            'generalization':generalization,
            'results':[]}
    save_json(output/'summary.json',report)
    for scene in scenes:
        base=output/scene.stem
        # Completed results can be reused when retrying a partly finished
        # milestone. Failed setup attempts stay available for inspection.
        destination=base
        retry=0
        while destination.exists() and not (destination/'video_checks.json').exists():
            retry+=1;destination=output/f'{scene.stem}_retry{retry:02d}'
        print(f'Epoch {args.epoch}: testing {scene.stem}; output {destination}',flush=True)
        if not (destination/'video_checks.json').exists():
            command=[sys.executable,'-u',str(ROOT/'evaluate.py'),'--config',str(args.config),
                '--checkpoint',str(args.checkpoint),'--run-name',args.run_name,
                '--generated-scene',str(scene),'--episode','0',
                '--seconds',str(args.seconds),'--output',str(destination)]
            with (output/f'{destination.name}.log').open('a') as log:
                process=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            if process.returncode:
                report['results'].append({'scene':scene.stem,'status':'evaluation_error',
                    'output':str(destination),'exit_code':process.returncode,
                    'log':str(output/f'{destination.name}.log')})
                save_json(output/'summary.json',report)
                continue
        result_file=destination/'result.json'
        if not result_file.exists() or not (destination/'video_checks.json').exists():
            report['results'].append({'scene':scene.stem,'status':'evaluation_error','output':str(destination),
                                      'error':'Missing result or decoded-video checks'})
        else:
            report['results'].append({'scene':scene.stem,'status':'complete','output':str(destination),
                'preview':str(destination/'preview.mp4'),**json.loads(result_file.read_text())})
        save_json(output/'summary.json',report)
    valid=[r for r in report['results'] if r['status']=='complete']
    report.update(status='complete' if len(valid)==len(scenes) else 'evaluation_errors',
                  completed_rollouts=len(valid),evaluation_errors=len(scenes)-len(valid),
                  successful_rollouts=sum(r['success'] for r in valid),
                  wall_seconds=time.time()-report['started_unix'])
    save_json(output/'summary.json',report)
    print(json.dumps(report,indent=2),flush=True)
    return report


def evaluate_milestone(output,epoch,step,config_file,run_name,writer):
    """Called synchronously by training, so training remains paused during tests."""
    import os
    import torch
    checkpoint=output/'checkpoints'/f'epoch_{epoch:04d}.pt'
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    if not checkpoint.exists():
        # last.pt is atomically replaced on every save, never modified in place.
        # This immutable hard link survives all later saves without a race.
        os.link(output/'last.pt',checkpoint)
    save_json(output/'evaluation_status.json',{'status':'evaluating','epoch':epoch,
        'step':step,'checkpoint':str(checkpoint)})
    writer.flush();torch.cuda.empty_cache()
    command=[sys.executable,'-u',str(ROOT/'evaluate_epoch.py'),'--config',str(config_file),
        '--run-name',run_name,'--checkpoint',str(checkpoint),'--epoch',str(epoch),'--step',str(step)]
    print(f'Epoch {epoch}: checkpoint saved; training paused for four reserved-size rollouts.',flush=True)
    log_file=output/f'evaluation_epoch_{epoch:04d}.log'
    with log_file.open('a') as log:
        process=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    summary_path=ROOT/'outputs/rollouts'/run_name/f'epoch_{epoch:04d}/summary.json'
    summary=json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if process.returncode or summary.get('status') not in ['complete','evaluation_errors']:
        save_json(output/'evaluation_status.json',{'status':'failed','epoch':epoch,'step':step,
            'exit_code':process.returncode,'log':str(log_file)})
        writer.add_scalar('evaluation/errors',4,step)
        print(f'Epoch {epoch}: evaluation setup failed; inspect {log_file}. Training continues.',flush=True)
    else:
        writer.add_scalar('evaluation/completed_rollouts',summary['completed_rollouts'],step)
        writer.add_scalar('evaluation/errors',summary['evaluation_errors'],step)
        # Always divide by the four planned cases. Also report error count so
        # setup failures cannot be confused with measured physical policy failures.
        writer.add_scalar('evaluation/successes_per_four_scenes',summary['successful_rollouts']/4,step)
        for result in summary['results']:
            if result['status']!='complete':continue
            prefix='evaluation/'+result['scene']+'/'
            for key in ['success','maximum_lift_m','final_hold_mean_lift_m','final_hold_drift_m',
                        'final_hold_max_tilt_deg','parts_stayed_inside']:
                writer.add_scalar(prefix+key,float(result[key]),step)
            for side,value in zip(['left','right'],result['final_contact_fraction']):
                writer.add_scalar(prefix+side+'_contact_fraction',value,step)
        save_json(output/'evaluation_status.json',{'status':summary['status'],'epoch':epoch,'step':step,
            'summary':str(summary_path),'successful_rollouts':summary['successful_rollouts'],
            'completed_rollouts':summary['completed_rollouts'],'evaluation_errors':summary['evaluation_errors']})
        print(f'Epoch {epoch}: evaluation finished; {summary["successful_rollouts"]}/4 successes, '
              f'{summary["evaluation_errors"]} setup errors. Training continues.',flush=True)
    writer.flush()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--run-name',required=True)
    parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--epoch',required=True,type=int)
    parser.add_argument('--step',required=True,type=int)
    parser.add_argument('--seconds',type=float,default=30.)
    parser.add_argument('--scene-dir',type=Path,help='Directory of explicit in-distribution scene definitions')
    parser.add_argument('--output',type=Path,help='Separate output folder for an explicit scene directory')
    args=parser.parse_args()
    if bool(args.scene_dir)!=bool(args.output):parser.error('--scene-dir and --output must be supplied together')
    if not 0<args.seconds<=120:parser.error('seconds must be in (0,120]')
    run(args)
