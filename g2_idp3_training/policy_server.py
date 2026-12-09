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

def serve(checkpoint,ready_file,action_steps=None,seed=None):
    torch.set_num_threads(4)
    model,ckpt=load_checkpoint(checkpoint)
    cfg=ckpt['config'];observations=cfg['policy']['observation_steps'];points=cfg['point_cloud']['num_points']
    seed = cfg['seed'] if seed is None else seed
    torch.manual_seed(seed);np.random.seed(seed)
    if action_steps is not None:
        model.n_action_steps=action_steps
        cfg['policy']['action_steps']=action_steps
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            try:
                size=int(self.headers['Content-Length'])
                if self.path not in ('/dp3','/dp3/batch','/dp3/residual'):raise ValueError('Unknown endpoint')
                batched = self.path != '/dp3'
                with_features = self.path == '/dp3/residual'
                if not 0<size<(16_000_000 if batched else 2_000_000):raise ValueError('Invalid observation payload')
                with np.load(io.BytesIO(self.rfile.read(size)),allow_pickle=False) as data:
                    state=data['state'];pc=data['point_cloud']
                    if not batched:
                        state,pc=state[None],pc[None]
                    if (state.ndim!=3 or not 1<=len(state)<=64 or state.shape[1:]!=(observations,16)
                            or pc.shape!=(len(state),observations,points,3)):
                        raise ValueError('Observation shape mismatch')
                    if not np.isfinite(state).all() or not np.isfinite(pc).all():raise ValueError('Nonfinite observation')
                    obs={'agent_pos':torch.from_numpy(state.copy()).float().cuda(),
                         'point_cloud':torch.from_numpy(pc.copy()).float().cuda()}
                started=time.monotonic()
                features = []
                hook = (model.obs_encoder.register_forward_hook(
                    lambda module, inputs, output: features.append(output.detach()))
                    if with_features else None)
                try:
                    with torch.inference_mode():
                        result = model.predict_action(obs)
                finally:
                    if hook is not None:
                        hook.remove()
                actions=result['action'].float().cpu().numpy()
                if not np.isfinite(actions).all():raise ValueError('Nonfinite DP3 actions')
                future=result['action_pred'][:,observations-1:].float().cpu().numpy()
                if not batched:actions,future=actions[0],future[0]
                response = {'actions': actions.tolist(), 'future_actions': future.tolist(),
                            'inference_seconds': time.monotonic()-started}
                if with_features:
                    response['features'] = features[0].reshape(len(actions), -1).float().cpu().tolist()
                payload = json.dumps(response).encode()
                self.send_response(200)
            except Exception as error:
                import traceback
                traceback.print_exc();payload=json.dumps({'error':str(error)}).encode();self.send_response(500)
            self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(payload)))
            self.end_headers();self.wfile.write(payload)
    server=HTTPServer(('127.0.0.1',0),Handler)
    save_json(ready_file,{'port':server.server_port,'checkpoint':str(checkpoint),'execute_steps':cfg['policy']['action_steps'],
        'observation_steps':observations,'point_cloud':cfg['point_cloud'],'seed':seed})
    print(f'iDP3 ready on localhost:{server.server_port}',flush=True);server.serve_forever()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--ready-file',required=True)
    p.add_argument('--action-steps',type=int)
    p.add_argument('--seed',type=int)
    args=p.parse_args();serve(args.checkpoint,args.ready_file,args.action_steps,args.seed)
