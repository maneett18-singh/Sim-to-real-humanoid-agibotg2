"""Local official GR00T inference bridge for native G2 camera images."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch
import g2_config  # Register the training embodiment.
from gr00t.policy.gr00t_policy import Gr00tPolicy

CAMERAS = ['head', 'wrist_left', 'wrist_right']
GROUPS = {'left_arm': slice(0, 7), 'right_arm': slice(7, 14),
          'left_gripper': slice(14, 15), 'right_gripper': slice(15, 16)}


def serve(checkpoint, ready_file, action_steps):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    policy = Gr00tPolicy('NEW_EMBODIMENT', str(checkpoint), device='cuda:0')
    if not policy.processor.letter_box_transform:
        raise RuntimeError('Checkpoint must use mixed-camera letterboxing')
    task_file = Path(__file__).parent/'datasets/train/meta/tasks.jsonl'
    task = json.loads(task_file.read_text().splitlines()[0])['task']

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            try:
                size = int(self.headers['Content-Length'])
                if not 0 < size < 25_000_000:
                    raise ValueError('Invalid observation size')
                with np.load(io.BytesIO(self.rfile.read(size)), allow_pickle=False) as data:
                    state = data['state'].astype(np.float32)
                    if state.shape != (16,) or not np.isfinite(state).all():
                        raise ValueError('Expected finite 16-D measured state')
                    videos = {}
                    for camera in CAMERAS:
                        image = data[camera]
                        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                            raise ValueError(f'Invalid RGB image: {camera}')
                        videos[camera] = image.copy()[None, None]
                observation = {
                    'video': videos,
                    'state': {key: state[index][None, None] for key, index in GROUPS.items()},
                    'language': {policy.language_key: [[task]]},
                }
                started = time.monotonic()
                # The official decoder already denormalizes and converts arm
                # deltas into absolute joint targets using the measured state.
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    prediction, _ = policy.get_action(observation)
                actions = np.concatenate([prediction[key][0] for key in GROUPS], axis=-1)
                if actions.ndim != 2 or actions.shape[1] != 16 or not np.isfinite(actions).all():
                    raise ValueError('Invalid G2 action chunk')
                payload = json.dumps({'actions': actions[:action_steps].tolist(),
                                      'inference_seconds': time.monotonic()-started}).encode()
                self.send_response(200)
            except Exception as error:
                traceback.print_exc()
                payload = json.dumps({'error': str(error)}).encode()
                self.send_response(500)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = HTTPServer(('127.0.0.1', 0), Handler)
    ready_file.write_text(json.dumps({'port': server.server_port,
                                     'checkpoint': str(checkpoint), 'execute_steps': action_steps}))
    print(f'GR00T ready on localhost:{server.server_port}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--ready-file', type=Path, required=True)
    parser.add_argument('--action-steps', type=int, default=8, choices=range(1, 17))
    args = parser.parse_args()
    serve(args.checkpoint.resolve(), args.ready_file, args.action_steps)
