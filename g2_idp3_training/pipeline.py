"""Resume preparation, train official iDP3, then run all four held-out scenes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from project import ROOT, load_config, save_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-name',default='idp3_g2_head54_v1')
    args=parser.parse_args();cfg=load_config()
    status_file=ROOT/'pipeline_status.json'
    status={'status':'running','run_name':args.run_name,'pid':__import__('os').getpid(),
            'started_unix':time.time(),'completed_rollouts':[]}
    def run(stage,arguments):
        status['stage']=stage;save_json(status_file,status)
        log=ROOT/'logs'/f'{stage}.log'
        print(f'{stage}: {log}',flush=True)
        with log.open('a') as output:
            subprocess.run([sys.executable,'-u',*arguments],cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,check=True)
    try:
        run('prepare',['prepare.py'])
        run('validate_dataset',['check_dataset.py'])
        output=ROOT/'outputs'/args.run_name
        state=output/'status.json'
        complete=state.exists() and json.loads(state.read_text())['status']=='complete' and (output/'inference_check.json').exists()
        if not complete:
            command=['train.py','--run-name',args.run_name]
            if (output/'last.pt').exists():command+=['--resume',str(output/'last.pt')]
            run('train',command)
        for episode in cfg['data']['validation_episodes']:
            folder=ROOT/'outputs/rollouts'/args.run_name/f'episode_{episode:03d}'
            if not (folder/'video_checks.json').exists():
                # Keep partial/failed rollouts and use a fresh folder for retry.
                if folder.exists():folder=folder.with_name(folder.name+f'_retry_{int(time.time())}')
                run(f'rollout_{episode:03d}',['evaluate.py','--run-name',args.run_name,
                    '--episode',str(episode),'--output',str(folder)])
            result=json.loads((folder/'result.json').read_text())
            status['completed_rollouts'].append({'episode':episode,'output':str(folder),'result':result})
            save_json(status_file,status)
        status['status']='complete';status['stage']='complete';save_json(status_file,status)
    except BaseException as error:
        status['status']='failed';status['error']=str(error);save_json(status_file,status);raise


if __name__=='__main__':main()
