"""Full-path branch selection for unfinished quotas; no physics pose writes.

Try different IK branches and nearby grasps on the same bin walls. A candidate
is eligible only after its descent and complete vertical lift pass the same
joint, self-collision and environment checks as the baseline planner.
"""
import itertools
import json
import time
import numpy as np
from configuration import save_json
from geometry import grasp_transforms,transform


def successful_joint_seeds(collector,joint_names):
    """Use same-family successful arm postures as IK guesses, never as replay."""
    import h5py
    root=collector.folder.parents[1]
    manifest=json.loads((root/'manifest.json').read_text())
    seeds=[];sources=[]
    for episode in reversed(manifest['episodes']):
        folder=root/episode;sample=json.loads((folder/'sample.json').read_text())
        if sample['family']!=collector.sample['family'] or sample.get('scenario_id')!=collector.sample['scenario_id']:
            continue
        with h5py.File(folder/'motion.hdf5') as h:
            names=h['joint_names'].asstr()[:].tolist()
            indices=[names.index(name) for name in joint_names]
            phases=h['phase'].asstr()[:]
            for phase in ['approach','descend']:
                rows=np.flatnonzero(phases==phase)
                if len(rows):seeds.append(h['state/joint/position'][int(rows[-1])][indices])
        sources.append(str(folder))
        if len(seeds)>=8:break
    save_json(collector.folder/'recovery_seed_sources.json',{'role':'IK initialization only; every path re-planned and validated',
                                                          'sources':sources,'seed_count':len(seeds)})
    return np.asarray(seeds,dtype=float).reshape(-1,len(joint_names))


def backoff_wrist_targets(collector,path):
    """Avoid pushing the loaded wrists into hard stops; original limits stay intact."""
    margin=collector.cfg['task']['recovery_planner'].get('wrist_stop_backoff_rad',0.)
    if not margin:return path
    positions=np.array(path[0],copy=True)
    props=collector.robot.dof_properties
    for name in ['idx27_arm_l_joint7','idx67_arm_r_joint7']:
        arm_index=collector.arm_names.index(name);index=collector.names.index(name)
        positions[:,arm_index]=np.clip(positions[:,arm_index],
            props['lower'][index]+margin,props['upper'][index]-margin)
    return positions,np.gradient(positions,1/60,axis=0)


def preflight(collector):
    settings=collector.cfg['task']['recovery_planner']
    planner=collector.planner;task=collector.cfg['task']
    bin_transform=transform(collector.initial_bin_pose[:3],collector.initial_bin_pose[3:])
    failures=[];started=time.monotonic()
    for offset,pitch,clearance in itertools.product(settings['grasp_x_offsets_m'],
            settings['grasp_pitches_deg'],settings['pregrasp_clearances_m']):
        grasp_task=dict(task,grasp_x_offset_m=offset,grasp_pitch_deg=pitch)
        left,right=grasp_transforms(bin_transform,grasp_task,collector.sample['geometry'])
        pre_left,pre_right=left.copy(),right.copy()
        for target in [pre_left,pre_right]:target[2,3]+=clearance
        candidates=planner.approach_candidates(pre_left,pre_right,collector.current_arm(),settings['approach_candidates'])
        for branch,goal in enumerate(candidates):
            if time.monotonic()-started>120:
                save_json(collector.folder/'recovery_planning.json',{'strategy':'full_path_preflight_v1',
                    'candidate_failures':failures,'seconds':time.monotonic()-started,'search_budget_s':120})
                raise RuntimeError('Full-lift preflight search reached its 120 second scene budget')
            try:
                lift_left,lift_right=left.copy(),right.copy()
                for target in [lift_left,lift_right]:target[2,3]+=task['lift_height_m']
                # Check both endpoints before hundreds of dense IK solves.
                # This rejects unreachable lift goals early while preserving
                # all subsequent continuity/collision/physical checks.
                grasp_goal=planner.solve_pair(left,right,goal)
                planner.solve_pair(lift_left,lift_right,grasp_goal)
                descend=planner.cartesian_path(pre_left,pre_right,left,right,
                    task['descend_duration_s'],knots=settings['descend_knots'],seed=goal)
                descend=backoff_wrist_targets(collector,descend)
                planner.validate_positions(descend[0])
                lift=planner.cartesian_path(left,right,lift_left,lift_right,
                    settings['lift_duration_s'],knots=settings['lift_knots'],seed=descend[0][-1])
                lift=backoff_wrist_targets(collector,lift)
                planner.validate_positions(lift[0])
                approach=planner.approach(goal)
                approach=backoff_wrist_targets(collector,approach)
                planner.validate_positions(approach[0])
            except RuntimeError as error:
                failures.append({'offset_m':offset,'pitch_deg':pitch,'clearance_m':clearance,
                                 'branch':branch,'reason':str(error)})
                save_json(collector.folder/'recovery_planning_progress.json',{
                    'candidate_failures':failures,'seconds':time.monotonic()-started})
                print(f'Preflight candidate rejected: offset={offset}, pitch={pitch}, branch={branch}: {error}',flush=True)
                continue
            result={'strategy':'full_path_preflight_v1','checked_before_execution':True,
                    'grasp_x_offset_m':offset,'grasp_pitch_deg':pitch,'branch':branch,
                    'approach_clearance_m':clearance,'candidate_failures':failures,
                    'seconds':time.monotonic()-started}
            save_json(collector.folder/'recovery_planning.json',result)
            save_json(collector.folder/'grasps.json',{'bin_start_pose':collector.initial_bin_pose.tolist(),
                'world_left':left.tolist(),'world_right':right.tolist(),
                'pregrasp_left':pre_left.tolist(),'pregrasp_right':pre_right.tolist(),
                'approach_clearance_m':clearance,'recovery':result})
            print(f'Full lift preflight passed: branch={branch}, offset={offset}, pitch={pitch}',flush=True)
            return approach,descend,lift
    save_json(collector.folder/'recovery_planning.json',{'strategy':'full_path_preflight_v1',
        'checked_before_execution':True,'candidate_failures':failures,'seconds':time.monotonic()-started})
    raise RuntimeError(f'No collision-free continuous full-lift branch among {len(failures)} candidate paths')


def correct_lift_height(collector):
    """Small measured-height correction through IK and contacts, never teleportation."""
    settings=collector.cfg['task']['recovery_planner']
    remaining=settings.get('lift_feedback_max_extra_m',0.)
    corrections=[]
    for _ in range(3):
        collector.hold(.3)
        height=float(collector.bin_pose()[2]-collector.initial_bin_pose[2])
        if height>=collector.cfg['task']['lift_height_m']-.002 or remaining<=0:break
        if not np.all(collector.contacts()>collector.cfg['validation']['contact_force_threshold_n']):break
        delta=min(remaining,.006,collector.cfg['task']['lift_height_m']-height)
        left,right=collector.planner.tcp(False),collector.planner.tcp(True)
        goal_left,goal_right=left.copy(),right.copy()
        for target in [goal_left,goal_right]:target[2,3]+=delta
        path=collector.planner.cartesian_path(left,right,goal_left,goal_right,1.,knots=41)
        path=backoff_wrist_targets(collector,path)
        collector.execute(path,'lift');remaining-=delta
        corrections.append({'measured_lift_before_m':height,'commanded_extra_m':delta})
    save_json(collector.folder/'lift_feedback.json',corrections)
