"""Create a labelled before/after video from two real ACT rollouts."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import av
import numpy as np
from PIL import Image, ImageDraw
from common import save_json


def compare(before, after, before_label='BEFORE: original ACT checkpoint (step 8000)',
            after_label='AFTER: 500 transition-focused fine-tuning updates'):
    destination = after/'comparison.mp4'
    if destination.exists():
        raise FileExistsError(destination)
    with ExitStack() as stack:
        videos = [stack.enter_context(av.open(str(p/'preview.mp4'))) for p in [before, after]]
        streams = [v.streams.video[0] for v in videos]
        if any(float(s.average_rate) != 30 or s.width != 960 or s.height != 350 for s in streams):
            raise ValueError('Expected matching 960x350, 30-FPS preview videos')
        output = stack.enter_context(av.open(str(destination), 'w'))
        stream = output.add_stream('libx264', rate=30)
        stream.width, stream.height, stream.pix_fmt = 960, 760, 'yuv420p'
        stream.options = {'crf':'20', 'preset':'fast'}
        count = 0
        # Compare the common duration without pretending a stopped rollout continued.
        for left, right in zip(videos[0].decode(video=0), videos[1].decode(video=0)):
            image = Image.new('RGB', (960, 760), (20,20,20))
            image.paste(left.to_image(), (0,30))
            image.paste(right.to_image(), (0,410))
            draw = ImageDraw.Draw(image)
            draw.text((10,8), before_label, fill='white')
            draw.text((10,388), after_label, fill='white')
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.asarray(image), format='rgb24')):
                output.mux(packet)
            count += 1
        for packet in stream.encode():
            output.mux(packet)
    results = {}
    for label, path in [('before', before), ('after', after)]:
        result = json.loads((path/'result.json').read_text())
        rollout = np.load(path/'rollout.npz')
        closed = rollout['raw_action'][:,14:] < .5
        result['gripper_closed_fraction'] = closed.mean(0).tolist()
        ids = np.flatnonzero(closed.all(1))
        result['first_both_grippers_close_seconds'] = float(ids[0]/30) if len(ids) else None
        results[label] = result
    results['comparison_frames'] = count
    results['labels'] = {'before':before_label,'after':after_label}
    save_json(after/'comparison.json', results)
    print(json.dumps(results, indent=2))
    print(f'Watch: {destination}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--before-label',default='BEFORE: original ACT checkpoint (step 8000)')
    parser.add_argument('--after-label',default='AFTER: 500 transition-focused fine-tuning updates')
    args = parser.parse_args()
    compare(args.before, args.after, args.before_label, args.after_label)
