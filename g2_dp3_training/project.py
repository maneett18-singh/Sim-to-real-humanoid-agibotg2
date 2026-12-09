"""Project paths and explicit configuration; no changes to the ACT project."""
import hashlib
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent
UPSTREAM_REVISION = '47385d9d6f5bde3f2ebdf2400ecb8261cc9e6b97'

def path(value):
    return (ROOT / value).resolve()

def load_config(filename=None):
    cfg=yaml.safe_load(Path(filename or ROOT/'config.yaml').read_text())
    p=cfg['policy'];d=cfg['data'];pc=cfg['point_cloud']
    if p['horizon']%4 or p['observation_steps']+p['action_steps']-1>p['horizon']:
        raise ValueError('Horizon must be divisible by 4 and cover observations plus executed actions')
    if not 0<len(d['validation_episodes'])<d['num_episodes'] or any(i<0 or i>=d['num_episodes'] for i in d['validation_episodes']):
        raise ValueError('Validation episodes must be inside the selected dataset')
    if not 0<pc['num_points']<=pc['candidate_limit']:raise ValueError('Require 0 < num_points <= candidate_limit')
    if any(low>=high for low,high in zip(pc['crop_min'],pc['crop_max'])):raise ValueError('Invalid workspace crop')
    return cfg

def save_json(filename, value):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    temporary = filename.with_suffix(filename.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(filename)

def signature(cfg):
    return hashlib.sha256(json.dumps({'data':cfg['data'], 'point_cloud':cfg['point_cloud']},sort_keys=True).encode()).hexdigest()
