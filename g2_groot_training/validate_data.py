"""CPU-only validation of registered G2 modalities and train-only relative stats."""
import json,sys
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parent
cfg=yaml.safe_load((ROOT/'config.yaml').read_text());sys.path.insert(0,str((ROOT/cfg['repo']).resolve()))
import g2_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.stats import generate_rel_stats
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
train=ROOT/cfg['train_data'];val=ROOT/cfg['validation_data']
generate_rel_stats(train,EmbodimentTag.NEW_EMBODIMENT)
loader=LeRobotEpisodeLoader(train,g2_config.g2_config)
validation=LeRobotEpisodeLoader(val,g2_config.g2_config)
assert len(loader)==50 and len(validation)==4
# Read one complete episode with all three real video streams through upstream loader.
episode=loader[0]
assert len(episode)>16
report={'train_episodes':len(loader),'validation_episodes':len(validation),'first_episode_frames':len(episode),
        'columns':list(episode.columns),'relative_statistics':'computed from train only','GPU_batch_verified':False}
(ROOT/'data_checks.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
