"""Necessary scheduling/override/resume checks without simulator execution."""
import copy
import json
import tempfile
from pathlib import Path
import h5py
from configuration import load_config,ROOT,save_json
from scenarios import validate_groups,effective_config,next_job,summary,recover_episodes


def main():
    cfg=load_config();original=copy.deepcopy(cfg)
    assert validate_groups(cfg)==100
    for group in cfg['scenario_groups']:
        effective=effective_config(cfg,group)
        assert effective['point_cloud']['num_points']==4096
        assert group['episodes']//2==5
    assert cfg==original
    groups={g['id']:g for g in cfg['scenario_groups']}
    assert effective_config(cfg,groups['left'])['bin']['position_m'][1]==.04
    assert effective_config(cfg,groups['right'])['bin']['position_m'][1]==-.04
    assert effective_config(cfg,groups['closer'])['bin']['position_m'][0]==.02
    assert effective_config(cfg,groups['farther'])['bin']['position_m'][0]==.10
    assert effective_config(cfg,groups['higher_approach'])['task']['approach_clearance_m']==.18
    assert cfg['task']['approach_clearance_m']==.10
    manifest={'seed':42,'attempts':[],'episodes':[],'attempts_per_success':5}
    seeds=set()
    for i in range(100):
        group,family,seed=next_job(cfg,manifest)
        assert seed not in seeds;seeds.add(seed)
        manifest['attempts'].append({'scenario_id':group['id'],'family':family,'seed':seed,'status':'accepted'})
    assert next_job(cfg,manifest) is None and summary(cfg,manifest)['complete']
    # Rejections exhaust only their own quota; they cannot become successes or
    # prevent the other bin family and later groups from being attempted.
    failed={'seed':42,'attempts':[{'scenario_id':'center','family':'original','status':'rejected'} for _ in range(25)]}
    assert next_job(cfg,failed)[1]=='nvidia'
    assert not summary(cfg,failed)['complete']
    assert summary(cfg,failed)['groups'][0]['families']['original']['exhausted']
    # Interrupted-after-rename recovery uses on-disk success evidence.
    with tempfile.TemporaryDirectory() as directory:
        folder=Path(directory)/'episodes/episode_000000';folder.mkdir(parents=True)
        with h5py.File(folder/'episode.hdf5','w') as h:h.attrs.update(success=True,complete=True)
        save_json(folder/'capture_result.json',{'success':True})
        save_json(folder/'sample.json',{'seed':123,'family':'nvidia','scenario_id':'center'})
        interrupted={'attempts':[{'seed':123,'family':'nvidia','scenario_id':'center','status':'running','folder':'attempts/attempt_000001'}],'episodes':[]}
        recover_episodes(directory,interrupted)
        assert interrupted['attempts'][0]['status']=='accepted'
        assert interrupted['episodes']==['episodes/episode_000000']
        assert next_job(cfg,dict(interrupted,seed=42))==next_job(cfg,json.loads(json.dumps(dict(interrupted,seed=42))))
    report={'success':True,'total':100,'per_group':10,'per_family_per_group':5,
        'checks':['placement axes','isolated overrides','higher approach','100 exact quotas','stable unique seeds',
                  'per-family exhaustion','no quota borrowing','atomic-rename resume recovery']}
    save_json(ROOT/'group_checks.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':main()
