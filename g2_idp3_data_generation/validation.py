"""Physics acceptance checks shared by the collector and CPU tests."""
import numpy as np
from scipy.spatial.transform import Rotation
from geometry import parts_inside
from configuration import ARM_NAMES


def validate_motion(file,cfg,corners,tracking_error=0.):
    v=cfg['validation'];failures=[]
    times=file['timestamp'][:];bin_poses=file['state/bin/pose'][:];phase=file['phase'].asstr()[:]
    lift=phase=='lift';hold=phase=='hold'
    height=float(bin_poses[-1,2]-bin_poses[0,2])
    tilt=np.degrees(np.arccos(np.clip(Rotation.from_quat(np.roll(bin_poses[:,3:],-1,axis=1)).as_matrix()[:,2,2],-1,1)))
    moving=lift&(bin_poses[:,2]>bin_poses[0,2]+.02)
    contact_mask=moving|hold
    forces=file['state/hand_bin_contact_force'][:]
    fractions=(forces[contact_mask]>v['contact_force_threshold_n']).mean(0) if contact_mask.any() else np.zeros(2)
    phase_contacts={name:((forces[mask]>v['contact_force_threshold_n']).mean(0) if mask.any() else np.zeros(2))
                    for name,mask in [('moving_lift',moving),('hold',hold)]}
    drift=float(np.ptp(bin_poses[hold,2])) if hold.any() else float('inf')
    contained=all(parts_inside(b,p,corners,v['part_containment_tolerance_m'],cfg['bin']['geometry']) for b,p in zip(bin_poses,file['state/parts/pose'][:]))
    if not v['lift_height_m'][0]<=height<=v['lift_height_m'][1]:failures.append('lift height outside tolerance')
    if not lift.any() or not hold.any() or np.max(tilt[lift|hold])>=v['max_tilt_deg']:failures.append('missing lift/hold or excessive bin tilt')
    if any(np.any(value<=v['minimum_contact_fraction']) for value in phase_contacts.values()):failures.append('insufficient sustained hand contact')
    if drift>=v['max_hold_drift_m']:failures.append('hold height drift')
    if not contained:failures.append('part left the bin')
    if 'joint_names' in file and 'action/arm_position' in file:
        names=file['joint_names'].asstr()[:].tolist()
        measured=file['state/joint/position'][:][:,[names.index(name) for name in ARM_NAMES]]
        tracking_error=max(tracking_error,float(np.max(np.abs(measured-file['action/arm_position'][:]))))
    if tracking_error>v['max_tracking_error_rad']:failures.append('joint tracking error')
    unintended=float(np.max(file['state/unintended_contact_force'][:])) if 'state/unintended_contact_force' in file else None
    if unintended is not None and unintended>v['max_unintended_contact_force_n']:failures.append('unintended arm/bin or arm/environment contact')
    if len(times)<2 or not np.allclose(np.diff(times),1/30,atol=1e-5):failures.append('non-continuous timestamps')
    finite=True
    def check(name,obj):
        nonlocal finite
        if hasattr(obj,'dtype') and obj.dtype.kind in 'fi' and not np.isfinite(obj[()]).all():finite=False
    file.visititems(check)
    if not finite:failures.append('non-finite numeric samples')
    return {'success':not failures,'failures':failures,'lift_height_m':height,'max_bin_tilt_deg':float(np.max(tilt[lift|hold])) if np.any(lift|hold) else None,
        'hand_contact_fraction':fractions.tolist(),'hold_height_drift_m':drift if np.isfinite(drift) else None,'all_parts_inside':contained,
        'contact_fraction_by_phase':{key:value.tolist() for key,value in phase_contacts.items()},
        'maximum_unintended_contact_force_n':unintended,
        'maximum_joint_tracking_error_rad':tracking_error,'frames':len(times),'fps':30,'finite_numeric_arrays':finite}
