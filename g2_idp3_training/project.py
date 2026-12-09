"""Project paths and explicit configuration; no changes to the ACT project."""
import hashlib
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent
UPSTREAM_REVISION = 'f5b27faabbb8952672dd3d6a21d0ba762d5dfabb'

def path(value):
    return (ROOT / value).resolve()

def load_config(filename=None):
    cfg=yaml.safe_load(Path(filename or ROOT/'config.yaml').read_text())
    p=cfg['policy'];d=cfg['data'];pc=cfg['point_cloud']
    if p['horizon']%4 or p['observation_steps']+p['action_steps']-1>p['horizon']:
        raise ValueError('Horizon must be divisible by 4 and cover observations plus executed actions')
    if not 0<=len(d['validation_episodes'])<d['num_episodes'] or any(i<0 or i>=d['num_episodes'] for i in d['validation_episodes']):
        raise ValueError('Validation episodes must be inside the selected dataset')
    if pc['num_points']!=4096 or pc['frame']!='camera_optical':raise ValueError('This experiment uses official head-camera 4096-point inputs')
    return cfg

def save_json(filename, value):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    temporary = filename.with_suffix(filename.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(filename)

def signature(cfg):
    return hashlib.sha256(json.dumps({'data':cfg['data'], 'point_cloud':cfg['point_cloud']},sort_keys=True).encode()).hexdigest()
