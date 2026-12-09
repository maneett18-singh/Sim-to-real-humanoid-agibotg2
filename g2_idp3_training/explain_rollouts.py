"""Make presentation videos from logged iDP3 observations and a seeded policy replay."""
import argparse
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import av
import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from model import load_checkpoint
from point_cloud import pose_matrix
from project import ROOT


def read_json(path):
    return json.loads(path.read_text())


@contextmanager
def video_writer(path, width, height, fps):
    temporary = path.with_suffix('.partial.mp4')
    with av.open(str(temporary), 'w') as output:
        stream = output.add_stream('libx264', rate=fps)
        stream.width, stream.height = width, height
        stream.pix_fmt = 'yuv420p'
        stream.options = {'crf': '20', 'preset': 'veryfast'}

        frame_index = 0

        def write(image, repeat=1):
            nonlocal frame_index
            frame = av.VideoFrame.from_ndarray(np.asarray(image), format='rgb24')
            frame = frame.reformat(format='yuv420p')
            for _ in range(repeat):
                frame.pts = frame_index
                output.mux(stream.encode(frame))
                frame_index += 1

        yield write
        output.mux(stream.encode())
    temporary.replace(path)


def policy_trace(model, data, ready, anchors):
    torch.manual_seed(ready['seed'])
    model.n_action_steps = ready['execute_steps']
    scheduler = model.noise_scheduler
    schedule_step = scheduler.step
    samples, timesteps = [], []
    recorded, commands, query_frames = [], [], []
    queries_to_show = set(anchors // model.n_action_steps * model.n_action_steps)
    max_error = 0.
    match = True

    def capture_step(model_output, timestep, sample, **kwargs):
        if not samples:
            samples.append(sample[0].detach().cpu().numpy().copy())
        result = schedule_step(model_output, timestep, sample, **kwargs)
        samples.append(result.prev_sample[0].detach().cpu().numpy().copy())
        timesteps.append(int(timestep))
        return result

    with torch.inference_mode():
        for frame in range(0, int(anchors[-1]) + 1, model.n_action_steps):
            # Recreate the padded observation history and consume RNG in query order.
            history = np.maximum(np.arange(frame - ready['observation_steps'] + 1, frame + 1), 0)
            observations = {
                'agent_pos': torch.from_numpy(data['state'][history][None]).float().cuda(),
                'point_cloud': torch.from_numpy(data['point_cloud'][history][None]).float().cuda(),
            }
            if frame in queries_to_show:
                samples.clear()
                timesteps.clear()
                with patch.object(scheduler, 'step', capture_step):
                    prediction = model.predict_action(observations)
                recorded.append(np.stack(samples))
                commands.append(prediction['action_pred'][0].cpu().numpy())
                query_frames.append(frame)
            else:
                prediction = model.predict_action(observations)
            expected = data['raw_action'][frame:frame + model.n_action_steps]
            actual = prediction['action'][0].cpu().numpy()[:len(expected)]
            max_error = max(max_error, float(np.max(np.abs(actual - expected))))
            match &= bool(np.allclose(actual, expected, rtol=0., atol=2e-4))

    return {
        'display_frames': anchors, 'query_frames': np.asarray(query_frames),
        'normalized_samples': np.stack(recorded), 'commands': np.stack(commands),
        'scheduler_timesteps': np.asarray(timesteps), 'max_absolute_command_error': max_error,
        'commands_match_recording': match,
    }


def project_optical(points, lens):
    # The policy logged optical XYZ (+X right, +Y down, +Z forward).
    x, y = (points[..., :2] / np.maximum(points[..., 2:], 1e-6)).T
    r2 = x*x + y*y
    radial = 1 + r2*(lens['k1'] + r2*(lens['k2'] + r2*lens['k3']))
    xd = x*radial + 2*lens['p1']*x*y + lens['p2']*(r2 + 2*x*x)
    yd = y*radial + lens['p1']*(r2 + 2*y*y) + 2*lens['p2']*x*y
    return np.stack([lens['fx']*xd + lens['cx'], lens['fy']*yd + lens['cy']], axis=-1)


def palette(stops):
    grid = np.arange(256)
    colors = np.asarray(stops)
    return np.stack([np.interp(grid, np.linspace(0, 255, len(colors)), c) for c in colors.T], axis=-1).astype('uint8')


DISTANCE = palette([(255, 228, 115), (242, 95, 87), (117, 51, 170), (53, 101, 205), (97, 207, 243)])
ACTION = palette([(64, 146, 245), (21, 32, 51), (253, 125, 67)])
BG = (13, 20, 32)
TEXT = (234, 241, 253)
MUTED = (169, 187, 213)


def cloud_view(cloud, size):
    """Fixed oblique orthographic view of camera-optical XYZ for one rollout."""
    yaw, pitch = np.radians([32, 20])
    right = np.array([np.cos(yaw), 0, -np.sin(yaw)])
    forward = np.array([np.sin(yaw), 0, np.cos(yaw)])
    down = np.array([0, np.cos(pitch), 0]) - np.sin(pitch)*forward
    sight = np.array([0, np.sin(pitch), 0]) + np.cos(pitch)*forward
    axes = np.stack([right, down], axis=1)
    reference = cloud[::30].reshape(-1, 3)
    reference = reference[np.isfinite(reference).all(axis=1) & (reference[:, 2] > 0)]
    lower, upper = np.quantile(reference @ axes, [.002, .998], axis=0)
    extent = np.array(size)
    center = (lower + upper)*.5
    scale = np.min((extent-24)/(upper-lower))

    def project(points):
        return (points @ axes - center)*scale + extent/2

    return project, sight


def point_cloud_image(points, view, size, bounds):
    width, height = size
    project, sight = view
    points = points[np.isfinite(points).all(axis=1) & (points[:, 2] > 0)]
    points = points[np.argsort(points @ sight)[::-1]]
    xy = np.rint(project(points)).astype(int)
    distances = np.linalg.norm(points, axis=1)
    indices = np.clip((distances-bounds[0])/(bounds[1]-bounds[0])*255, 0, 255).astype('uint8')
    colors = DISTANCE[indices]
    image = np.full((height, width, 3), BG, dtype='uint8')
    for dx, dy in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]:
        x, y = xy[:, 0]+dx, xy[:, 1]+dy
        valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        image[y[valid], x[valid]] = colors[valid]
    return Image.fromarray(image)


def get_fk():
    # Reuse the USD joint-frame FK that was used for the earlier DP3 overlays.
    spec = importlib.util.spec_from_file_location(
        'dp3_action_geometry', ROOT.parent/'g2_dp3_training/visualize_actions.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Kinematics.from_usd(ROOT.parent/'GenieSimAssets/robot/G2_omnipicker/robot_fix.usda')


def path_projector(folder, calibration, fk):
    source = Path(read_json(folder/'evaluation.json')['source'])
    with h5py.File(source/'motion.hdf5') as motion:
        joint_names = motion['joint_names'].asstr()[:]
        arm_names = motion['arm_joint_names'].asstr()[:]
        world_from_base = np.asarray(calibration['world_from_base'])
        for index in (0, len(motion['timestamp'])//2, len(motion['timestamp'])-1):
            joints = dict(zip(joint_names, motion['state/joint/position'][index]))
            tcp_world = fk.tcp(joints) @ world_from_base[:3, :3].T + world_from_base[:3, 3]
            if np.max(np.linalg.norm(tcp_world-motion['state/tcp_pose'][index, :, :3], axis=1)) > .002:
                raise ValueError(f'FK does not match recorded TCP for {source.name}')

    initial_joints = read_json(folder/'initial_state.json')['joints']

    def project(state, commands, camera_pose):
        joints = dict(zip(joint_names, initial_joints))
        trajectory = []
        for action in np.vstack([state, commands]):
            joints.update(zip(arm_names, action[:14]))
            trajectory.append(fk.tcp(joints))
        world_from_camera = pose_matrix(camera_pose)
        camera_from_base = np.linalg.solve(world_from_camera, world_from_base)
        camera_usd = np.asarray(trajectory) @ camera_from_base[:3, :3].T + camera_from_base[:3, 3]
        optical = camera_usd * [1, -1, -1]
        return optical.transpose(1, 0, 2)

    return project


def label(draw, pos, message, size=19, color=TEXT, bold=False):
    draw.text(pos, message, font=FONTS[size, bold], fill=color)


FONTS = {(size, bold): ImageFont.truetype(
    f'/usr/share/fonts/truetype/dejavu/DejaVuSans{"-Bold" if bold else ""}.ttf', size)
    for size in (16, 19, 22, 26, 32) for bold in (False, True)}


def distance_key(canvas, x, y, width, bounds):
    canvas.paste(Image.fromarray(DISTANCE[None]).resize((width, 8)), (x, y))
    draw = ImageDraw.Draw(canvas)
    label(draw, (x, y+10), f'{bounds[0]:.2f} m  near', 16, MUTED)
    label(draw, (x+width-75, y+10), f'{bounds[1]:.1f} m  far', 16, MUTED)


def draw_paths(rgb, paths, scale, color=(85, 252, 122)):
    draw = ImageDraw.Draw(rgb)
    for hand, points in enumerate(paths):
        xy = [tuple(point * scale) for point in points]
        # Solid left hand, dotted right hand. First dot is measured TCP.
        for i, (a, b) in enumerate(zip(xy, xy[1:])):
            if hand == 0 or i % 2 == 0:
                draw.line([a, b], fill=color, width=3)
        for i, (x, y) in enumerate(xy):
            radius = 5 if i == 0 else 2
            draw.ellipse((x-radius, y-radius, x+radius, y+radius),
                         outline=color, fill=None if i == 0 else color, width=2)


def render(folder, out, data, trace, projector, calibration, lens, bounds, pickup, first_action, result):
    out.mkdir(exist_ok=True)
    width, height = calibration['resolution']
    lift = data['lift']
    push = result.get('bin_push')
    compare_before = None
    if push and push['first_post_push_query_frame'] is not None:
        compare_before = trace['query_frames'][trace['query_frames'] <= push['start_frame']][-1]
    amber = (255, 186, 91)
    mapping = dict(zip(trace['query_frames'], range(len(trace['query_frames']))))
    anchors = set(trace['display_frames'])
    fps = 30
    explainer_fps = 24
    # Freeze each observation long enough to see all ten updates.
    view = cloud_view(data['point_cloud'], (width, height))
    updates = len(trace['scheduler_timesteps'])
    ticks = updates + 1
    with av.open(str(folder/'head.mp4')) as rgb_video, \
            video_writer(out/'point_cloud.mp4', width, height+82, fps) as write_cloud, \
            video_writer(out/'diffusion_explainer.mp4', 1280, 720, explainer_fps) as write_explainer:
        frames = 0
        for frame, rgb_frame in enumerate(rgb_video.decode(video=0)):
            cloud = point_cloud_image(data['point_cloud'][frame], view, (width, height), bounds)
            canvas = Image.new('RGB', (width, height+82), BG)
            canvas.paste(cloud, (0, 44))
            draw = ImageDraw.Draw(canvas)
            label(draw, (12, 8), 'Head point cloud  |  iDP3 input', 22, bold=True)
            label(draw, (width-98, 11), f'{frame/fps:.2f} s', 19, MUTED)
            distance_key(canvas, 12, height+47, width-24, bounds)
            write_cloud(canvas)
            frames += 1

            if frame not in anchors:
                continue
            selected = trace['query_frames'][np.searchsorted(trace['query_frames'], frame, side='right')-1]
            j = mapping[selected]
            compare = compare_before is not None and selected == push['first_post_push_query_frame']
            # The cloud describes the displayed frame. Use its camera to
            # project the final TCP path from the latest actual policy query.
            rgb = rgb_frame.to_image().resize((460, 288))
            prediction = trace['commands'][j, first_action:]
            optical_paths = projector(data['state'][selected], prediction, data['camera_pose'][frame])
            scale = np.array([460/width, 288/height])
            final_view = rgb.copy()
            cloud_panel = cloud.resize((460, 288))
            final_cloud = cloud_panel.copy()
            if compare:
                previous = trace['commands'][mapping[compare_before], first_action:]
                paths = projector(data['state'][compare_before], previous, data['camera_pose'][frame])
                draw_paths(final_view, [project_optical(path, lens) for path in paths], scale, amber)
                draw_paths(final_cloud, [view[0](path) for path in paths], scale, amber)
            draw_paths(final_view, [project_optical(path, lens) for path in optical_paths], scale)
            draw_paths(final_cloud, [view[0](path) for path in optical_paths], scale)

            card = Image.new('RGB', (1280, 720), BG)
            draw = ImageDraw.Draw(card)
            title = 'How iDP3 uses a point cloud to plan a lift'
            if push:
                direction = 'Forward push (away from robot)' if push['direction'] == 'away' else 'Backward push (toward robot)'
                title = f'iDP3 replanning after a bin push  |  {direction}'
            label(draw, (24, 18), title, 26 if push else 32, bold=True)
            peak = float(np.max(lift))*100
            pickup_status = f'Pickup at {pickup/fps:.2f} s' if pickup is not None else 'No pickup under the 2 cm contact criterion'
            label(draw, (24, 59), f'{folder.name}   |   {pickup_status}   |   Peak lift {peak:.1f} cm', 19, MUTED)
            label(draw, (24, 107), '1  Observe the 3D scene', 22, bold=True)
            label(draw, (506, 107), '2  Denoise actions', 22, bold=True)
            label(draw, (796, 107), '3  Predict hand motion', 22, bold=True)
            distance_key(card, 26, 454, 454, bounds)
            label(draw, (24, 503), '4,096 XYZ points  |  oblique 3D view', 19)
            label(draw, (24, 532), 'Color shows distance from the head camera.', 16, MUTED)
            label(draw, (24, 593), 'Two observation frames and measured joints.', 16, MUTED)
            label(draw, (24, 563), f'Video frame {frame} ({frame/fps:.2f}s)   |   Bin height +{max(0, lift[frame])*100:.1f} cm', 16)
            if push:
                event = 'Before the push'
                if frame >= push['start_frame']:
                    dx = (data['bin_pose'][frame, 0]-push['reference_bin_x_m'])*100
                    stage = 'Force applied' if frame in push['applied_frames'] else 'After the push'
                    event = f'{stage}  |  Bin X shift {dx:+.1f} cm'
                label(draw, (24, 620), event, 19, amber, bold=True)
            else:
                label(draw, (24, 620), 'Snapshots through pickup or end of rollout.', 16, MUTED)
            path_key = 'Amber: before push  |  Green: new plan' if compare else 'Green lines show predicted hand paths.'
            label(draw, (796, 452), path_key, 19)
            label(draw, (796, 483), 'Solid left  ·  dotted right  ·  circle at measured start', 16, MUTED)
            label(draw, (796, 514), 'Apply 15 commands, observe again, and replan.', 19)
            if compare:
                label(draw, (796, 584), 'First policy query after the push', 19, amber, bold=True)
            if push and frame == len(lift)-1:
                outcome = 'Completed lift and hold' if result['success'] else 'Missed the full lift-and-hold criteria'
                label(draw, (796, 620), outcome, 19, amber, bold=True)
            verification = 'Replay verified against saved raw commands' if trace['commands_match_recording'] else 'Replay differs from original commands'
            label(draw, (24, 669), f'{verification}   |   Policy query frame {selected}   |   Proposed paths do not guarantee a lift.', 19, MUTED)
            for stage, sample in enumerate(trace['normalized_samples'][j]):
                panel = card.copy()
                draw = ImageDraw.Draw(panel)
                panel.paste(final_cloud if stage == updates else cloud_panel, (24, 155))
                panel.paste(final_view if stage == updates else rgb, (796, 155))
                # Columns are time slots, rows are normalized action channels.
                heat = ACTION[np.rint((np.clip(sample.T, -1, 1)+1)*127.5).astype('uint8')]
                panel.paste(Image.fromarray(heat).resize((256, 256), Image.Resampling.NEAREST), (506, 181))
                draw.line((506, 405, 762, 405), fill=TEXT)
                draw.line((522, 181, 522, 437), fill=TEXT)
                stage_name = 'Start with Gaussian noise' if stage == 0 else f'DDIM update {stage} / {updates}'
                label(draw, (506, 153), stage_name, 16, bold=True)
                label(draw, (506, 445), '16 action slots across time →', 16)
                label(draw, (506, 474), '14 arm + 2 gripper channels', 16)
                label(draw, (506, 501), 'First slot precedes execution.', 16, MUTED)
                panel.paste(Image.fromarray(ACTION[None]).resize((256, 8)), (506, 543))
                label(draw, (506, 554), '−1     normalized target     +1', 16, MUTED)
                if stage == updates:
                    label(draw, (796, 548), 'Final commands mapped through robot kinematics.', 16, MUTED)
                repeat = 22 if stage == updates else (8 if stage == 0 else 3)
                write_explainer(panel, repeat)

    if frames != len(lift):
        raise ValueError(f'{folder.name}: RGB and point-cloud frame counts differ')
    np.savez_compressed(out/'denoise_trace.npz', **trace)
    expected = {'point_cloud.mp4': frames,
                'diffusion_explainer.mp4': len(anchors)*(22+8+3*(ticks-2))}
    for filename, count in expected.items():
        with av.open(str(out/filename)) as video:
            if sum(1 for _ in video.decode(video=0)) != count:
                raise ValueError(f'Incomplete video: {out/filename}')
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rollouts', type=Path, default=ROOT/'outputs/rollouts/idp3_g2_grouped97_300epochs_v1/epoch_0300_in_distribution')
    parser.add_argument('--stride', type=int, default=16, help='Recorded frames between explainer snapshots')
    args = parser.parse_args()
    if args.stride < 1:
        parser.error('--stride must be positive')
    folders = sorted(path.parent for path in args.rollouts.glob('*/rollout.npz'))
    if not folders:
        parser.error('No recorded rollouts found')
    out = args.rollouts/'point_cloud_explainers'
    out.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    model, _ = load_checkpoint(read_json(folders[0]/'server_ready.json')['checkpoint'])
    fk = get_fk()
    for folder in folders:
        print(f'{folder.name}: replaying diffusion', flush=True)
        ready = read_json(folder/'server_ready.json')
        with np.load(folder/'rollout.npz') as arrays:
            data = dict(arrays)
        cfg = read_json(folder/'config.json')
        force_threshold = cfg['validation']['contact_force_threshold_n']
        clear_of_table = (data['lift'] >= .02) & (data['contact'] > force_threshold).all(axis=1)
        start = np.flatnonzero(np.convolve(clear_of_table, np.ones(5), 'valid') == 5)
        pickup = int(start[0]) if len(start) else None
        last = (min(pickup+args.stride-1, len(clear_of_table)-1) if pickup is not None
                else len(clear_of_table)-1)
        result = read_json(folder/'result.json')
        push = result.get('bin_push')
        anchors = np.arange(0, last + 1, args.stride)
        if push:
            event = push['start_frame']
            replan = push['first_post_push_query_frame']
            before = event // ready['execute_steps'] * ready['execute_steps']
            # Start just before the perturbation and keep close-ups around the first replan.
            nearby = np.arange(max(0, event-args.stride*2), min(last+1, event+96), args.stride)
            landmarks = [before, push['applied_frames'][-1], len(clear_of_table)-1]
            if replan is not None:
                landmarks.append(replan)
            if pickup is not None:
                landmarks.append(pickup)
            anchors = np.unique(np.r_[nearby, np.arange(event+96, last+1, 60), landmarks])
        trace = policy_trace(model, data, ready, anchors)
        calibration = read_json(folder/'point_cloud_calibration.json')
        lens = {k.rsplit(':', 1)[-1]: v for k,v in calibration['authored_lens'].items()}
        if calibration['point_cloud_frame'] != 'camera_optical':
            raise ValueError('Projection requires optical-frame points')
        projector = path_projector(folder, calibration, fk)
        target = out/folder.name
        print(f'{folder.name}: encoding; replay max error {trace["max_absolute_command_error"]:.3g}', flush=True)
        videos = render(folder, target, data, trace, projector, calibration, lens,
                        (.25, 1.4), pickup, ready['observation_steps']-1, result)
        metadata = {
            'pickup_frame': pickup, 'pickup_rule': '2 cm above start with both contacts for five frames',
            'peak_lift_m': float(data['lift'].max()), 'full_task_success': result['success'],
            'display_stride_frames': args.stride, 'policy_execute_steps': ready['execute_steps'],
            'prediction_slots': int(trace['commands'].shape[1]),
            'diffusion_steps': len(trace['scheduler_timesteps']), 'video_frame_counts': videos,
            'commands_match_recording': trace['commands_match_recording'],
            'max_absolute_command_error': trace['max_absolute_command_error'],
            'point_cloud': 'Exact logged optical XYZ, shown in an oblique 3D view and colored by camera distance',
            'point_distance_color_range_m': [.25, 1.4],
        }
        if push:
            metadata['bin_push'] = push
        (target/'summary.json').write_text(json.dumps(metadata, indent=2)+'\n')
        print(f'{folder.name}: done ({target})', flush=True)


if __name__ == '__main__':
    main()
