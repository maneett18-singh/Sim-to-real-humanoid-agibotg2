"""Validate both geometries/approaches, then collect the requested grouped batch."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import time
import yaml
from configuration import ROOT,load_config,save_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--output',type=Path,default=ROOT/'datasets/grouped_100')
    args=parser.parse_args();cfg=load_config()
    diagnostics=ROOT/'diagnostics';diagnostics.mkdir(exist_ok=True)
    preflight=copy.deepcopy(cfg)
    preflight['scenario_groups']=[copy.deepcopy(g) for g in cfg['scenario_groups'] if g['id'] in ['center','higher_approach']]
    for group in preflight['scenario_groups']:group['episodes']=2
    config_file=diagnostics/'grouped_preflight.yaml'
    config_file.write_text(yaml.safe_dump(preflight,sort_keys=False))
    state={'status':'running','stage':'preflight','pid':__import__('os').getpid(),'started_unix':time.time(),
           'output':str(args.output.resolve()),'preflight_output':str(ROOT/'datasets/grouped_preflight')}
    state_file=ROOT/'grouped_pipeline_status.json';save_json(state_file,state)
    def collect(output,extra):
        command=[sys.executable,'-u',str(ROOT/'batch.py'),'--grouped','--seed',str(args.seed),'--output',str(output),*extra]
        if (output/'manifest.json').exists():command+=['--resume']
        subprocess.run(command,cwd=ROOT,check=True)
    try:
        pilot=ROOT/'datasets/grouped_preflight'
        collect(pilot,['--config',str(config_file),'--preview-every','1'])
        # Check explicit goal separation AND achieved end-of-approach TCPs.
        import h5py
        import numpy as np
        import zarr
        checked=[]
        manifest=json.loads((pilot/'manifest.json').read_text())
        dataset=zarr.open(str(pilot/'dataset.zarr'),mode='r')
        expected_samples=[json.loads((pilot/e/'sample.json').read_text()) for e in manifest['episodes']]
        assert dataset.attrs['episode_scenarios']==[s['scenario_id'] for s in expected_samples]
        assert dataset.attrs['episode_bin_families']==[s['family'] for s in expected_samples]
        for episode in manifest['episodes']:
            folder=pilot/episode;sample=json.loads((folder/'sample.json').read_text())
            grasps=json.loads((folder/'grasps.json').read_text());clearance=sample['approach_clearance_m']
            expected=.18 if sample['scenario_id']=='higher_approach' else .10
            for side in ['left','right']:
                np.testing.assert_allclose(grasps['pregrasp_'+side][2][3]-grasps['world_'+side][2][3],expected,atol=1e-8)
            with h5py.File(folder/'episode.hdf5') as h:
                phase=h['phase'].asstr()[:];last=np.flatnonzero(phase=='approach')[-1]
                actual=h['state/tcp_pose'][last,:,:3]
                target=np.array([grasps['pregrasp_left'],grasps['pregrasp_right']])[:,:3,3]
                error=float(np.max(np.linalg.norm(actual-target,axis=1)))
                if error>.025:raise RuntimeError(f'Approach endpoint tracking error {error:.4f} m')
                if h.attrs['scenario_id']!=sample['scenario_id'] or h.attrs['bin_family']!=sample['family']:raise RuntimeError('Scenario metadata mismatch')
            checked.append({'scenario':sample['scenario_id'],'family':sample['family'],
                'clearance_m':clearance,'tcp_endpoint_error_m':error,'episode':str(folder)})
        save_json(diagnostics/'grouped_physics_checks.json',{'success':True,'episodes':checked})
        state['stage']='collect_100';save_json(state_file,state)
        collect(args.output.resolve(),['--preview-every','10'])
        state['status']='complete';state['stage']='complete';save_json(state_file,state)
    except BaseException as error:
        state['status']='failed';state['error']=str(error);save_json(state_file,state);raise


if __name__=='__main__':main()
