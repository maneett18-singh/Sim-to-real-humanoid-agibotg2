"""Prepare three-camera points, train DP3, then test unchanged 8-action control."""
import json,subprocess,sys,traceback
from pathlib import Path
import av
from project import ROOT,save_json
name='dp3_g2_54_multiview_v1'
status=ROOT/'multiview_status.json'
try:
    steps=[('prepare',['prepare.py']),('train',['train.py','--run-name',name]),
           ('evaluate',['evaluate.py','--run-name',name,'--episode','4','--action-steps','8',
                        '--output',str(ROOT/'outputs/rollouts'/name)])]
    for stage,arguments in steps:
        if stage=='train' and (ROOT/'outputs'/name/'status.json').exists():
            old=json.loads((ROOT/'outputs'/name/'status.json').read_text())
            if old.get('status')=='complete':continue
            if (ROOT/'outputs'/name/'last.pt').exists():arguments+=['--resume',str(ROOT/'outputs'/name/'last.pt')]
        if stage=='evaluate' and (ROOT/'outputs/rollouts'/name/'result.json').exists():continue
        log=ROOT/'logs'/f'{name}_{stage}.log'
        save_json(status,{'status':'running','stage':stage,'run_name':name,'log':str(log),'smoothing':False})
        with log.open('a') as stream:
            subprocess.run([sys.executable,*arguments],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    folder=ROOT/'outputs/rollouts'/name
    result=json.loads((folder/'result.json').read_text());checks={}
    for camera in ['head','wrist_left','wrist_right','preview']:
        with av.open(str(folder/(camera+'.mp4'))) as c:
            frames=sum(1 for _ in c.decode(video=0));assert frames==result['frames']
            checks[camera]=frames
    save_json(folder/'video_checks.json',checks)
    save_json(status,{'status':'complete','run_name':name,'result':result,'preview':str(folder/'preview.mp4'),'smoothing':False})
except BaseException as error:
    previous=json.loads(status.read_text()) if status.exists() else {}
    save_json(status,{**previous,'status':'failed','error':str(error)})
    traceback.print_exc();raise
