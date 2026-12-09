"""Named scenario overrides, quotas, stable seeds and progress summaries."""
from collections import Counter
import copy
import hashlib
import re
import json
import math
from pathlib import Path

FAMILIES=('original','nvidia')


def effective_config(cfg,group):
    result=copy.deepcopy(cfg)
    result.pop('scenario_groups',None)
    for section,values in group.get('overrides',{}).items():
        if section not in result or not isinstance(values,dict):raise ValueError(f'Unknown override section: {section}')
        for key,value in values.items():
            if key not in result[section]:raise ValueError(f'Unknown override: {section}.{key}')
            result[section][key]=copy.deepcopy(value)
    return result


def validate_groups(cfg):
    groups=cfg.get('scenario_groups',[])
    if not groups:raise ValueError('Grouped mode requires scenario_groups')
    identifiers=[]
    for group in groups:
        identifier=group['id'];count=group['episodes']
        if not isinstance(group.get('label'),str) or not group['label'].strip():raise ValueError('Each scenario needs a readable label')
        if not re.fullmatch('[a-z][a-z0-9_]*',identifier):raise ValueError('Use stable lowercase scenario IDs')
        if type(count) is not int or count<2 or count%2:raise ValueError('Each group needs an even positive count for equal bin quotas')
        identifiers.append(identifier)
        effective=effective_config(cfg,group)
        for key in ['span_scale_range','height_scale_range']:
            low,high=effective['bin'][key]
            if not .85<=low<=high<=1.15:raise ValueError(f'{identifier}: {key} overlaps reserved size bands')
        low,high=effective['bin']['mass_range_kg']
        if not (math.isfinite(low) and math.isfinite(high) and 0<low<=high):raise ValueError('Empty-bin mass range must be finite, positive and ordered')
        if any(v<0 for v in effective['bin']['xy_variation_m']):raise ValueError('Placement variation must be nonnegative')
        if effective['task']['approach_clearance_m']<=0:raise ValueError('Approach clearance must be positive')
    if len(set(identifiers))!=len(identifiers):raise ValueError('Scenario IDs must be unique')
    return sum(group['episodes'] for group in groups)


def counts(manifest,identifier,family):
    attempts=[a for a in manifest['attempts'] if a.get('scenario_id')==identifier and a['family']==family]
    return sum(a['status']=='accepted' for a in attempts),len(attempts)


def next_job(cfg,manifest):
    """Choose an unfinished family without borrowing another family's quota."""
    multiplier=manifest.get('attempts_per_success',5)
    for group in cfg['scenario_groups']:
        quota=group['episodes']//2
        available=[]
        for family in FAMILIES:
            accepted,attempted=counts(manifest,group['id'],family)
            cap=manifest.get('max_attempts_per_family',multiplier*quota)
            if accepted<quota and attempted<cap:
                available.append((accepted,FAMILIES.index(family),family,attempted))
        if available:
            _,_,family,attempted=min(available)
            material=f'{manifest["seed"]}|{group["id"]}|{family}|{attempted}'
            seed=int.from_bytes(hashlib.sha256(material.encode()).digest()[:4],'little')
            return group,family,seed
    return None


def summary(cfg,manifest):
    groups=[]
    for group in cfg['scenario_groups']:
        quota=group['episodes']//2;families={}
        selected=[a for a in manifest['attempts'] if a.get('scenario_id')==group['id']]
        for family in FAMILIES:
            accepted,attempted=counts(manifest,group['id'],family)
            families[family]={'requested':quota,'accepted':accepted,'attempts':attempted,
                'exhausted':accepted<quota and attempted>=manifest.get('max_attempts_per_family',manifest.get('attempts_per_success',5)*quota)}
        groups.append({'id':group['id'],'label':group['label'],'requested':group['episodes'],
            'accepted':sum(f['accepted'] for f in families.values()),'families':families,
            'rejections':dict(Counter(a.get('reason','unknown') for a in selected if a['status']=='rejected')),
            'total_attempt_seconds':sum(a.get('total_seconds',0.) for a in selected)})
    return {'complete':all(g['accepted']==g['requested'] for g in groups),'groups':groups}


def write_summary(output,cfg,manifest,include_bytes=False):
    from configuration import save_json
    output=Path(output);report=summary(cfg,manifest)
    fields=('span_scale','height_scale','bin_mass_kg','bin_yaw_deg','approach_clearance_m')
    for group in report['groups']:
        accepted=[a for a in manifest['attempts'] if a.get('scenario_id')==group['id'] and a['status']=='accepted']
        samples=[json.loads((output/a['folder']/'sample.json').read_text()) for a in accepted]
        group['measured_ranges']={field:[min(s[field] for s in samples),max(s[field] for s in samples)]
            for field in fields if samples}
        if samples:
            group['measured_ranges']['bin_x_m']=[min(s['bin_position_m'][0] for s in samples),max(s['bin_position_m'][0] for s in samples)]
            group['measured_ranges']['bin_y_m']=[min(s['bin_position_m'][1] for s in samples),max(s['bin_position_m'][1] for s in samples)]
            group['measured_ranges']['yaw_offset_deg']=[min(s['bin_yaw_deg']-(90 if s['family']=='original' else 0) for s in samples),max(s['bin_yaw_deg']-(90 if s['family']=='original' else 0) for s in samples)]
            group['measured_ranges']['hand_span_m']=[min(.594*s['span_scale'] for s in samples),max(.594*s['span_scale'] for s in samples)]
            group['measured_ranges']['height_m']=[min(.22*s['height_scale'] for s in samples),max(.22*s['height_scale'] for s in samples)]
        group['previews']=[str(Path(a['folder'])/'head.mp4') for a in accepted if (output/a['folder']/'head.mp4').exists()]
        if include_bytes:group['bytes']=sum(p.stat().st_size for a in accepted for p in (output/a['folder']).rglob('*') if p.is_file())
    save_json(output/'group_summary.json',report)
    return report


def recover_episodes(output,manifest):
    """Recover an interruption between atomic directory rename and manifest save."""
    import h5py
    output=Path(output);found=[]
    for folder in sorted((output/'episodes').glob('episode_*')):
        with h5py.File(folder/'episode.hdf5') as episode:
            if not episode.attrs.get('complete') or not episode.attrs.get('success'):
                raise ValueError(f'Cannot resume with an incomplete accepted episode: {folder}')
        result=json.loads((folder/'capture_result.json').read_text())
        if not result['success']:raise ValueError(f'Invalid capture: {folder}')
        sample=json.loads((folder/'sample.json').read_text())
        matches=[a for a in manifest['attempts'] if a['seed']==sample['seed'] and a['family']==sample['family']
                 and a.get('scenario_id','ungrouped')==sample.get('scenario_id','ungrouped')]
        if len(matches)!=1:raise ValueError(f'Accepted episode has no unique matching attempt: {folder}')
        relative=str(folder.relative_to(output));matches[0].update(status='accepted',folder=relative);found.append(relative)
    recorded={a['folder'] for a in manifest['attempts'] if a['status']=='accepted'}
    if recorded!=set(found):raise ValueError('Accepted manifest entries and episode folders disagree')
    manifest['episodes']=found
