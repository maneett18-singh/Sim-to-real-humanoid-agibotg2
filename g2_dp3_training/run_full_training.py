"""Prepare matching ACT data, then start a new DP3 training run."""
import subprocess,sys
from pathlib import Path
from project import ROOT,save_json
name='dp3_g2_54_v1'
status=ROOT/'full_training_status.json'
try:
    for stage,arguments in [('prepare',['prepare.py']),('train',['train.py','--run-name',name])]:
        log=ROOT/'logs'/f'{name}_{stage}.log'
        save_json(status,{'status':'running','stage':stage,'run_name':name,'log':str(log)})
        with log.open('a') as stream:
            subprocess.run([sys.executable,*arguments],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    save_json(status,{'status':'complete','run_name':name})
except BaseException as error:
    save_json(status,{'status':'failed','run_name':name,'error':str(error)})
    raise
