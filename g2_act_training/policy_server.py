"""Local ACT inference bridge: Isaac Sim keeps its own Python environment."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
import time

import numpy as np
import torch
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.processor.factory import load_pretrained_policy_processors
from common import CAMERAS, save_json


def serve(checkpoint, ready_file):
    torch.set_num_threads(4)
    cfg = ACTConfig.from_pretrained(checkpoint)
    cfg.device = "cuda:0"
    model = ACTPolicy.from_pretrained(checkpoint, config=cfg).eval()
    pre, post = load_pretrained_policy_processors(str(checkpoint))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size < 5_000_000:
                    raise ValueError("Invalid observation size")
                with np.load(io.BytesIO(self.rfile.read(size)), allow_pickle=False) as data:
                    state = data["state"]
                    if state.shape != (16,) or not np.isfinite(state).all():
                        raise ValueError("Expected finite 16-D G2 state")
                    batch = {"observation.state": torch.from_numpy(state.copy()).float()}
                    for camera in CAMERAS:
                        image = data[camera]
                        if image.shape != (320, 320, 3) or image.dtype != np.uint8:
                            raise ValueError("Expected padded 320x320 RGB camera images")
                        batch[f"observation.images.{camera}"] = torch.from_numpy(image.copy()).permute(2, 0, 1).float()/255
                started = time.monotonic()
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    predicted = model.predict_action_chunk(pre(batch))
                actions = post(predicted.float()).cpu().numpy()[0]
                if actions.shape != (cfg.chunk_size, 16) or not np.isfinite(actions).all():
                    raise ValueError("Invalid ACT prediction")
                payload = json.dumps({"actions": actions[:cfg.n_action_steps].tolist(),
                                      "inference_seconds": time.monotonic()-started}).encode()
                self.send_response(200)
            except Exception as error:
                import traceback
                traceback.print_exc()
                payload = json.dumps({"error": str(error)}).encode()
                self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    save_json(ready_file, {"port": server.server_port, "checkpoint": str(checkpoint),
                          "chunk_size": cfg.chunk_size, "execute_steps": cfg.n_action_steps})
    print(f"ACT ready on localhost:{server.server_port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ready-file", type=Path, required=True)
    args = parser.parse_args()
    serve(args.checkpoint.resolve(), args.ready_file)
