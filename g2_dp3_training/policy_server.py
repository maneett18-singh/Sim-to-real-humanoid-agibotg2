"""Local DP3 bridge: two consecutive head point-cloud/state observations -> actions."""
import argparse
from http.server import BaseHTTPRequestHandler,HTTPServer
import io
import json
import time
import numpy as np
import torch
from model import load_checkpoint
from project import save_json

def serve(checkpoint,ready_file,action_steps=None):
    torch.set_num_threads(4)
    model,ckpt=load_checkpoint(checkpoint)
    cfg=ckpt['config'];observations=cfg['policy']['observation_steps'];points=cfg['point_cloud']['num_points']
    if action_steps is not None:
        model.n_action_steps=action_steps
        cfg['policy']['action_steps']=action_steps
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            try:
                size=int(self.headers['Content-Length'])
                if not 0<size<2_000_000:raise ValueError('Invalid observation payload')
                with np.load(io.BytesIO(self.rfile.read(size)),allow_pickle=False) as data:
                    state=data['state'];pc=data['point_cloud']
                    if state.shape!=(observations,16) or pc.shape!=(observations,points,3):raise ValueError('Observation shape mismatch')
                    if not np.isfinite(state).all() or not np.isfinite(pc).all():raise ValueError('Nonfinite observation')
                    obs={'agent_pos':torch.from_numpy(state.copy()).float()[None].cuda(),
                         'point_cloud':torch.from_numpy(pc.copy()).float()[None].cuda()}
                started=time.monotonic()
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):result=model.predict_action(obs)
                actions=result['action'].float().cpu().numpy()[0]
                if not np.isfinite(actions).all():raise ValueError('Nonfinite DP3 actions')
                future=result['action_pred'][0,cfg['policy']['observation_steps']-1:].float().cpu().numpy()
                payload=json.dumps({'actions':actions.tolist(),'future_actions':future.tolist(),'inference_seconds':time.monotonic()-started}).encode()
                self.send_response(200)
            except Exception as error:
                import traceback
                traceback.print_exc();payload=json.dumps({'error':str(error)}).encode();self.send_response(500)
            self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(payload)))
            self.end_headers();self.wfile.write(payload)
    server=HTTPServer(('127.0.0.1',0),Handler)
    save_json(ready_file,{'port':server.server_port,'checkpoint':str(checkpoint),'execute_steps':cfg['policy']['action_steps']})
    print(f'DP3 ready on localhost:{server.server_port}',flush=True);server.serve_forever()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--ready-file',required=True)
    p.add_argument('--action-steps',type=int)
    args=p.parse_args();serve(args.checkpoint,args.ready_file,args.action_steps)
