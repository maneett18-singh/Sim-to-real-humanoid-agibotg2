"""Run the unseen NVIDIA KLT test after the active four-scene evaluation."""
import json
import subprocess
import sys
import time
from project import ROOT, save_json


def main():
    state_file=ROOT/'nvidia_rollout_status.json'
    status={'status':'queued','episode':23,'scene':'nvidia-klt','run_name':'idp3_g2_head54_v1'}
    save_json(state_file,status)
    try:
        deadline=time.monotonic()+7200
        while True:
            pipeline=json.loads((ROOT/'pipeline_status.json').read_text())
            if pipeline['status']=='complete':break
            if pipeline['status']=='failed':raise RuntimeError('Main evaluation failed; inspect pipeline_status.json')
            if time.monotonic()>deadline:raise TimeoutError('Main evaluation did not finish within two hours')
            time.sleep(10)
        folder=ROOT/'outputs/rollouts/idp3_g2_head54_v1/nvidia_klt_ep023'
        if folder.exists():folder=folder.with_name(folder.name+f'_{int(time.time())}')
        status.update(status='running',output=str(folder));save_json(state_file,status)
        with (ROOT/'logs/rollout_nvidia_klt.log').open('w') as log:
            subprocess.run([sys.executable,'-u',str(ROOT/'evaluate.py'),
                '--run-name',status['run_name'],'--episode','23','--scene','nvidia-klt',
                '--output',str(folder)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        status.update(status='complete',result=json.loads((folder/'result.json').read_text()))
        save_json(state_file,status)
    except BaseException as error:
        status.update(status='failed',error=str(error));save_json(state_file,status);raise


if __name__=='__main__':main()
