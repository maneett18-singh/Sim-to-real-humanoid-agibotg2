"""Plain training loop around the official DP3 loss, with local logs and full resume."""
import argparse
import os
import copy
import json
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from project import ROOT,load_config,path,save_json,UPSTREAM_REVISION
from dataset import G2Dataset
from model import build_model,make_normalizer

def device_batch(batch,device):
    return {k:device_batch(v,device) if isinstance(v,dict) else v.to(device) for k,v in batch.items()}

def run(args):
    cfg=load_config(args.config); tc=cfg['training'];device=tc['device']
    torch.set_num_threads(tc['cpu_threads'])
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    output=path('outputs')/args.run_name
    if output.exists() and not args.resume:raise FileExistsError(f'Use a new run name or --resume: {output}')
    output.mkdir(parents=True,exist_ok=True)
    train=G2Dataset(path(cfg['data']['output']),cfg)
    val=G2Dataset(path(cfg['data']['output']),cfg,validation=True)
    checks=json.loads((ROOT/'dataset_checks.json').read_text()) if (ROOT/'dataset_checks.json').exists() else {}
    if checks.get('signature')!=train.root.attrs['signature']:
        from check_dataset import check
        check(cfg)
    model=build_model(cfg,make_normalizer(train.normalization_arrays())).to(device)
    ema=copy.deepcopy(model).eval()
    for parameter in ema.parameters():parameter.requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=tc['learning_rate'],weight_decay=tc['weight_decay'])
    start=0;best=float('inf')
    if args.resume:
        saved=torch.load(args.resume,map_location='cpu',weights_only=False)
        if saved['config']!=cfg:raise ValueError('Resume configuration differs from checkpoint')
        model.load_state_dict(saved['model']);ema.load_state_dict(saved['ema'])
        # Upstream LinearNormalizer recreates its ParameterDict on CPU on load.
        # Move the whole policy after loading, including those new parameters.
        model.to(device);ema.to(device)
        optimizer.load_state_dict(saved['optimizer']);start=saved['step'];best=saved['best_validation']
        torch.set_rng_state(saved['rng']);torch.cuda.set_rng_state_all(saved['cuda_rng'])
        np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng'])
    writer=SummaryWriter(str(output/'tensorboard'),purge_step=start if args.resume else None)
    limit=start+5 if args.smoke_test else min(tc['steps'],args.stop_after or tc['steps'])
    # Replacement sampling makes the resume position explicit and does not cross episodes.
    generator=torch.Generator().manual_seed(cfg['seed']+start)
    sampler=torch.utils.data.RandomSampler(train,replacement=True,num_samples=max(1,limit-start)*tc['batch_size'],generator=generator)
    loader=DataLoader(train,batch_size=tc['batch_size'],sampler=sampler,num_workers=tc['num_workers'],pin_memory=True)
    # Fixed evenly spaced samples cover all four holdouts and the whole motion,
    # rather than evaluating only the first scene's approach frames.
    val_indices=np.linspace(0,len(val)-1,min(len(val),tc['validation_batches']*tc['batch_size']),dtype=np.int64)
    val_loader=DataLoader(torch.utils.data.Subset(val,val_indices),batch_size=tc['batch_size'],shuffle=False,num_workers=0)
    started=time.monotonic();last_saved=start
    save_json(output/'configuration.json',cfg)
    save_json(output/'provenance.json',{'upstream_revision':UPSTREAM_REVISION,'model':'original DP3',
        'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'train_episodes':train.episodes,
        'validation_episodes':val.episodes,'training_from_scratch':True})

    saved_snapshot={}
    def save(step,filename):
        temporary=output/(filename+'.tmp')
        if saved_snapshot.get('step')==step and saved_snapshot['path'].exists():
            temporary.unlink(missing_ok=True)
            os.link(saved_snapshot['path'],temporary)
            temporary.replace(output/filename)
            return
        torch.save({'config':cfg,'model':model.state_dict(),'ema':ema.state_dict(),
            'optimizer':optimizer.state_dict(),'step':step,'best_validation':best,
            'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
            'numpy_rng':np.random.get_state(),'python_rng':random.getstate()},temporary)
        temporary.replace(output/filename)
        saved_snapshot.update(step=step,path=output/filename)

    for step,batch in enumerate(loader,start+1):
        model.train();batch=device_batch(batch,device);optimizer.zero_grad(set_to_none=True)
        # BF16 is tested on the 5090; no pretrained weights or RGB encoder involved.
        with torch.autocast('cuda',dtype=torch.bfloat16):loss,details=model.compute_loss(batch)
        if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss at {step}')
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
        if not torch.isfinite(grad):raise FloatingPointError(f'Nonfinite gradients at {step}')
        optimizer.step()
        with torch.no_grad():
            decay=min(tc['ema_decay'],(1+step)/(10+step))
            for target,source in zip(ema.parameters(),model.parameters()):target.lerp_(source,1-decay)
        if step%tc['log_every']==0 or args.smoke_test:
            elapsed=time.monotonic()-started
            writer.add_scalar('train/loss',loss.item(),step)
            writer.add_scalar('train/grad_norm',grad.item(),step)
            writer.add_scalar('system/updates_per_second',(step-start)/elapsed,step)
            writer.add_scalar('system/gpu_allocated_gb',torch.cuda.max_memory_allocated()/1e9,step)
            print(f'Step {step}/{limit}: loss={loss.item():.6f} updates/s={(step-start)/elapsed:.2f}',flush=True)
        if step%tc['validate_every']==0 or step==limit:
            ema.eval();values=[]
            # Fixed random validation noise makes checkpoint scores comparable.
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(cfg['seed']+1000)
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    for i,vbatch in enumerate(val_loader):
                        if i>=tc['validation_batches']:break
                        vloss,_=ema.compute_loss(device_batch(vbatch,device));values.append(vloss.item())
            score=float(np.mean(values));writer.add_scalar('validation/diffusion_loss',score,step)
            observation={k:v[:1].to(device) for k,v in next(iter(val_loader))['obs'].items()}
            torch.cuda.synchronize();inference_start=time.monotonic()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):prediction=ema.predict_action(observation)['action']
            torch.cuda.synchronize()
            if prediction.shape!=(1,cfg['policy']['action_steps'],16) or not torch.isfinite(prediction).all():
                raise ValueError('Invalid validation inference')
            writer.add_scalar('system/inference_seconds',time.monotonic()-inference_start,step)
            print(f'Validation step {step}: {score:.6f}',flush=True)
            if score<best:best=score;save(step,'best.pt')
        if step%tc['save_every']==0 or step==limit:
            save(step,'last.pt')
            if not args.smoke_test:save(step,f'step_{step:06d}.pt')
            # Keep only two periodic full snapshots in addition to last and best.
            old=sorted(output.glob('step_*.pt'))[:-2]
            for file in old:file.unlink()
            last_saved=step
        save_json(output/'status.json',{'status':'smoke_complete' if args.smoke_test and step==limit else ('complete' if step==tc['steps'] else 'checkpointed') if step==limit else 'training',
            'step':step,'target_steps':limit,'last_loss':loss.item(),'best_validation':best if np.isfinite(best) else None,
            'elapsed_seconds':time.monotonic()-started,'checkpoint_step':last_saved})
        writer.flush()
    writer.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=str,default=None)
    parser.add_argument('--run-name')
    parser.add_argument('--smoke-test',action='store_true')
    parser.add_argument('--resume',type=str)
    parser.add_argument('--stop-after',type=int,help='Save and exit at this global update; used to verify resume on the actual training run')
    args=parser.parse_args()
    if args.run_name is None:args.run_name='dp3_smoke' if args.smoke_test else 'dp3_g2_v1'
    run(args)
