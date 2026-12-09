"""One Kit process for all scene attempts, numeric execution and head capture."""
import argparse
import copy
import gc
import json
import os
from pathlib import Path
import sys
import time
import traceback

parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args();output=args.output.resolve()
project=Path(__file__).resolve().parent
sys.path.insert(0,str(output/'runtime'));sys.path.insert(1,str(output/'runtime/vendor'))
import common
sys.path.insert(1,str(project))
from sim_compat import preload_ruckig
preload_ruckig()
os.chdir(output/'runtime');os.environ['LOG_DIR']=str(output)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'renderer':'RealTimePathTracing',
    'extra_args':['--/persistent/rtx/modes/rt2/enabled=true']})
app._carb_settings.set('/physics/cooking/ujitsoCollisionCooking',False)
app._carb_settings.set('/omni/replicator/asyncRendering',False)
app._carb_settings.set('/app/asyncRendering',False)
from isaacsim.core.utils import extensions
extensions.enable_extension('isaacsim.ros2.bridge')
saved=sys.modules.pop('coverage',None);sys.modules['coverage']=None
import numba
sys.modules.pop('coverage',None)
if saved is not None:sys.modules['coverage']=saved
from common.warp_compat import add_warp_torch_namespace
add_warp_torch_namespace()
# Explicitly preserve the working cuRobo 0.7.x / modern Torch compatibility fix.
from curobo.opt.newton.lbfgs import LBFGSOpt
original_lbfgs=LBFGSOpt.__init__
def initialize_lbfgs(self,config=None):
    if config is not None:config.use_cuda_kernel=False
    original_lbfgs(self,config);self.use_cuda_kernel=False
LBFGSOpt.__init__=initialize_lbfgs

import numpy as np
import torch
from isaacsim.core.api import World
from configuration import save_json,sample_episode
from scene import build_scene
from collect import Collector
from capture import capture_episode
from scenarios import next_job,effective_config,counts,write_summary


def cleanup(collector):
    if collector is not None:
        collector.recording=False
        if collector.file is not None:collector.file.close();collector.file=None
        for camera in collector.cameras.values():
            camera._render_product.hydra_texture.set_updates_enabled(False)
    world=World.instance()
    if world is not None:world.stop();world.clear();World.clear_instance()
    import omni.usd
    omni.usd.get_context().new_stage()
    for _ in range(3):app.update()
    gc.collect();torch.cuda.empty_cache()


def run():
    cfg=json.loads((output/'config.json').read_text())
    profiles=json.loads((output/'asset_profiles.json').read_text())
    manifest=json.loads((output/'manifest.json').read_text())
    target=manifest['num_demos'];limit=manifest['max_attempts'];seed=manifest['seed']
    families=['original','nvidia'];session_start=time.monotonic()
    while len(manifest['episodes'])<target and len(manifest['attempts'])<limit:
        index=len(manifest['attempts']);group=None
        if manifest.get('grouped'):
            job=next_job(cfg,manifest)
            if job is None:break
            group,family,attempt_seed=job
            episode_cfg=effective_config(cfg,group)
        else:
            family=families[len(manifest['episodes'])%2];attempt_seed=seed+index;episode_cfg=cfg
        folder=output/'attempts'/f'attempt_{index:06d}';folder.mkdir(parents=True)
        attempt={'index':index,'seed':attempt_seed,'family':family,'scenario_id':group['id'] if group else 'ungrouped',
            'folder':str(folder.relative_to(output)),'status':'running'}
        manifest['attempts'].append(attempt);save_json(output/'manifest.json',manifest)
        if manifest.get('grouped'):write_summary(output,cfg,manifest)
        c=None;t=time.monotonic();stage='sampling'
        print(f'Attempt {index+1}/{limit}: {attempt["scenario_id"]}/{family}; successes {len(manifest["episodes"])}/{target}',flush=True)
        try:
            np.random.seed(attempt['seed']%2**32);torch.manual_seed(attempt['seed'])
            sample=sample_episode(episode_cfg,attempt['seed'],family,profiles[family],attempt['scenario_id'])
            effective=copy.deepcopy(episode_cfg);effective['bin']['geometry']=sample['geometry']
            effective['bin']['mass_kg']=sample['bin_mass_kg']
            recovery=manifest.get('recovery_planner',{}).get('settings',{})
            profile=recovery.get('profiles',{}).get(f'{attempt["scenario_id"]}/{family}')
            if profile:
                effective['task']['recovery_planner']=profile
                sample['planner_strategy']=recovery['version']
            save_json(folder/'config.json',effective);save_json(folder/'sample.json',sample)
            stage='scene';started=time.monotonic();build_scene(folder,effective,sample,output/'runtime',{})
            attempt['scene_build_seconds']=time.monotonic()-started
            stage='initialization';started=time.monotonic();c=Collector(folder,effective,sample,output/'runtime')
            attempt['initialization_seconds']=time.monotonic()-started
            actual_mass=float(c.bin.get_masses()[0]);inertia=np.asarray(c.bin.get_inertias())[0].reshape(3,3)
            if abs(actual_mass-sample['bin_mass_kg'])>1e-4 or not np.all(np.linalg.eigvalsh(inertia)>0):
                raise RuntimeError('Assigned mass/inertia were not applied correctly')
            save_json(folder/'mass_properties.json',{'requested_mass_kg':sample['bin_mass_kg'],
                'actual_mass_kg':actual_mass,'inertia_kg_m2':inertia.tolist()})
            stage='simulate';started=time.monotonic();c.run();attempt['simulation_seconds']=time.monotonic()-started
            attempt.update(c.timings)
            preview=manifest['preview_every']>0 and len(manifest['episodes'])%manifest['preview_every']==0
            if group and manifest['preview_every']>0 and counts(manifest,group['id'],family)[0]==0:preview=True
            stage='capture'
            for retry in range(3):
                try:
                    report=capture_episode(c,folder,effective,sample,preview);attempt['capture']=report;break
                except Exception:
                    if retry==2:raise
                    traceback.print_exc();print(f'Capture retry {retry+1}/2; same physical episode',flush=True)
            destination=output/'episodes'/f'episode_{len(manifest["episodes"]):06d}'
            destination.parent.mkdir(exist_ok=True);folder.rename(destination)
            attempt.update(status='accepted',folder=str(destination.relative_to(output)))
            manifest['episodes'].append(str(destination.relative_to(output)))
            print(f'ACCEPTED {len(manifest["episodes"])}/{target}: {family}',flush=True)
        except Exception as error:
            attempt.update(status='rejected',reason=str(error));traceback.print_exc()
            save_json(folder/'failure.json',{'reason':str(error),'type':type(error).__name__})
            print(f'REJECTED: {error}',flush=True)
            if stage=='scene' or isinstance(error,(KeyError,AttributeError,ImportError,TypeError)):raise
        finally:
            cleanup(c);c=None
            attempt['total_seconds']=time.monotonic()-t
            manifest['worker_seconds']=time.monotonic()-session_start
            save_json(output/'manifest.json',manifest)
            if manifest.get('grouped'):write_summary(output,cfg,manifest)
    manifest['status']='captured' if len(manifest['episodes'])==target else 'attempt_limit_reached'
    save_json(output/'manifest.json',manifest)
    if manifest['status']!='captured':raise RuntimeError(f'Only {len(manifest["episodes"])}/{target} successes after {len(manifest["attempts"])} attempts; available quotas or attempt budget exhausted')


try:run()
except BaseException:
    traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
app.close()
