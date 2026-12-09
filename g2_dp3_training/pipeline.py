"""Sequential authorized experiment: prepare -> train/resume -> physical evaluation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime
import traceback
import av
from project import ROOT,save_json

def run(name):
    logs=ROOT/'logs';logs.mkdir(exist_ok=True)
    status=ROOT/'pipeline_status.json';start=time.monotonic()
    def stage(label,arguments):
        save_json(status,{'status':'running','stage':label,'run_name':name,'log':str(logs/(label+'.log'))})
        print('Starting',label,flush=True)
        with (logs/(label+'.log')).open('a') as stream:
            subprocess.run([sys.executable,*map(str,arguments)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    try:
        stage('prepare',['prepare.py'])
        stage('check_dataset',['check_dataset.py'])
        output=ROOT/'outputs'/name
        training_status=json.loads((output/'status.json').read_text()) if (output/'status.json').exists() else {}
        if training_status.get('status')!='complete':
            last=output/'last.pt'
            if not last.exists():stage('train_first_1000',['train.py','--run-name',name,'--stop-after','1000'])
            stage('train_resume',['train.py','--run-name',name,'--resume',last])
        results=[]
        for episode,scene in [(4,'original'),(23,'original'),(34,'original'),(40,'original'),(23,'nvidia-klt')]:
            label=f'eval_{scene}_{episode:03d}'
            folder=ROOT/'outputs/rollouts'/f'{name}_{scene}_{episode:03d}'
            if folder.exists() and not (folder/'result.json').exists():
                folder=folder.with_name(folder.name+'_retry_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
            if not (folder/'result.json').exists():
                stage(label,['evaluate.py','--run-name',name,'--episode',episode,'--scene',scene,'--output',folder])
            result=json.loads((folder/'result.json').read_text())
            decoded={}
            for filename in ['head.mp4','wrist_left.mp4','wrist_right.mp4','preview.mp4']:
                with av.open(str(folder/filename)) as container:
                    stream=container.streams.video[0]
                    count=sum(1 for _ in container.decode(video=0))
                    if count!=result['frames'] or float(stream.average_rate)!=30:raise ValueError(f'Video alignment failed: {folder/filename}')
                decoded[filename]=count
            save_json(folder/'video_checks.json',decoded)
            results.append({'episode':episode,'scene':scene,'directory':str(folder),'result':result})
        save_json(ROOT/'experiment_results.json',{'run_name':name,'elapsed_seconds':time.monotonic()-start,
            'original_bin_successes':sum(r['result']['success'] for r in results if r['scene']=='original'),
            'original_bin_trials':4,'nvidia_klt_success':results[-1]['result']['success'],'evaluations':results})
        save_json(status,{'status':'complete','run_name':name,'results':str(ROOT/'experiment_results.json')})
    except BaseException as error:
        previous=json.loads(status.read_text()) if status.exists() else {}
        save_json(status,{**previous,'status':'failed','error':str(error)})
        traceback.print_exc();raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-name',default='dp3_g2_v1')
    run(p.parse_args().run_name)
