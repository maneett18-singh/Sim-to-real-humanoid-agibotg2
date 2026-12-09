"""Official iDP3 settings with G2 data, TensorBoard and local checkpoints."""
import argparse
import copy
import json
import math
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from project import ROOT, load_config, path, save_json, UPSTREAM_REVISION
from dataset import G2Dataset
from model import build_model, make_normalizer
from diffusion_policy_3d.model.diffusion.ema_model import EMAModel


def device_batch(batch, device):
    return {k: device_batch(v, device) if isinstance(v, dict) else v.to(device)
            for k, v in batch.items()}


def training_budget(tc, sample_count):
    updates_per_epoch = math.ceil(sample_count/tc['batch_size'])
    maximum = tc.get('max_steps')
    if maximum is not None and (not isinstance(maximum, int) or maximum <= 0):
        raise ValueError('max_steps must be a positive integer or null')
    total = maximum if maximum is not None else tc['epochs']*updates_per_epoch
    return updates_per_epoch, total, math.ceil(total/updates_per_epoch)


def run(args):
    cfg = load_config(args.config); tc = cfg['training']
    if args.max_steps is not None:tc['max_steps'] = args.max_steps
    dataset_path = path(cfg['data']['output'])
    if not (dataset_path/'.zgroup').is_file():
        raise SystemExit(
            f'Dataset is not ready: {dataset_path}\n'
            'Head-depth capture and Zarr export must finish before training.\n'
            'If scripts/run_all.sh is already running, wait: it starts training automatically.\n'
            'Check: cat pipeline_status.json')
    torch.set_num_threads(tc['cpu_threads'])
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed']); random.seed(cfg['seed'])
    output = ROOT/'outputs'/args.run_name
    if output.exists() and not args.resume:
        raise FileExistsError(f'Use a new run name or --resume: {output}')
    dataset = G2Dataset(dataset_path, cfg)
    output.mkdir(parents=True, exist_ok=True)
    expected_train = cfg['data']['num_episodes']-len(set(cfg['data']['validation_episodes']))
    if len(dataset.ends) != cfg['data']['num_episodes'] or len(dataset.episodes) != expected_train:
        raise ValueError('Prepared dataset does not match configured episode count and split')
    from check_dataset import check
    checks_path = ROOT/'dataset_checks.json'
    if not checks_path.exists() or json.loads(checks_path.read_text()).get('signature') != dataset.root.attrs['signature']:
        check(cfg)
    normalization_arrays = dataset.normalization_arrays()
    model = build_model(cfg, make_normalizer(normalization_arrays))
    initialized_from = str(args.init_checkpoint) if args.init_checkpoint else None
    expanded_action_channels = []
    if args.init_checkpoint:
        reference = torch.load(args.init_checkpoint, map_location='cpu', weights_only=False)
        if (reference['config']['policy'] != cfg['policy']
                or reference['config']['point_cloud'] != cfg['point_cloud']):
            raise ValueError('Fine-tuning needs the same policy and point-cloud configuration as the checkpoint')
        # Start with the deployed EMA weights. DDIM clips normalized commands
        # to [-1, 1], so widen action limits when a new label falls outside them.
        model.load_state_dict(reference['ema'])
        action_stats = model.normalizer['action'].get_input_stats()
        lower = action_stats['min'].detach().cpu().numpy()
        upper = action_stats['max'].detach().cpu().numpy()
        actions = normalization_arrays['action']
        expanded_action_channels = np.flatnonzero(
            (actions.min(axis=0) < lower) | (actions.max(axis=0) > upper)
        ).tolist()
        if expanded_action_channels:
            model.set_normalizer(make_normalizer({'action': np.vstack((lower, upper, actions))}))
            print(f'Expanded normalized action limits for channels {expanded_action_channels}.', flush=True)
        del reference
    model.to(tc['device'])
    ema = copy.deepcopy(model).eval()
    ema_update = EMAModel(ema, power=tc['ema_power'], max_value=tc['ema_decay'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc['learning_rate'],
        betas=tuple(tc['optimizer_betas']), eps=1e-8, weight_decay=tc['weight_decay'])
    updates_per_epoch, total_updates, epochs = training_budget(tc, len(dataset))
    def lr_scale(step):
        if step < tc['warmup_steps']:
            return step/max(1, tc['warmup_steps'])
        progress = (step-tc['warmup_steps'])/max(1, total_updates-tc['warmup_steps'])
        return max(0., .5*(1+math.cos(math.pi*progress)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    step = 0
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=False)
        if saved['config'] != cfg:raise ValueError('Resume configuration differs')
        initialized_from = saved.get('initialized_from')
        expanded_action_channels = saved.get('expanded_action_channels', [])
        model.load_state_dict(saved['model']); ema.load_state_dict(saved['ema'])
        model.to(tc['device']); ema.to(tc['device'])
        optimizer.load_state_dict(saved['optimizer']); scheduler.load_state_dict(saved['scheduler'])
        step = saved['step']; ema_update.optimization_step = step
        torch.set_rng_state(saved['rng']); torch.cuda.set_rng_state_all(saved['cuda_rng'])
        np.random.set_state(saved['numpy_rng']); random.setstate(saved['python_rng'])
    writer = SummaryWriter(str(output/'tensorboard'), purge_step=step if args.resume else None)
    limit = min(step+5,total_updates) if args.smoke_test else total_updates
    if step >= limit:raise ValueError('Checkpoint has already reached the requested update limit')
    started = time.monotonic(); first_step = step
    save_json(output/'configuration.json', cfg)
    save_json(output/'provenance.json', {
        'upstream_revision': UPSTREAM_REVISION, 'model': 'official iDP3',
        'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(),
        'train_episodes': dataset.episodes, 'test_episodes': cfg['data']['validation_episodes'],
        'training_from_scratch': initialized_from is None,
        'initialized_from': initialized_from,
        'expanded_action_channels': expanded_action_channels,
        'precision': 'float32', 'epochs': epochs,
        'github_epochs': tc['epochs'], 'max_steps_override': tc.get('max_steps'),
        'updates_per_epoch': updates_per_epoch, 'total_updates': total_updates,
        'evaluation_every_epochs':args.evaluate_every_epochs,
        'resumed_from':str(args.resume) if args.resume else None,'resume_step':first_step,
        'adaptations': ['G2 16-D state/actions', 'configured episode split and train-only action stats',
                        'TensorBoard and local checkpoints', 'CUDA 12.8 environment']})

    def save():
        temporary = output/'last.pt.tmp'
        torch.save({'config': cfg, 'model': model.state_dict(), 'ema': ema.state_dict(),
            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'initialized_from': initialized_from, 'expanded_action_channels': expanded_action_channels,
            'step': step, 'rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
            'numpy_rng': np.random.get_state(), 'python_rng': random.getstate()}, temporary)
        temporary.replace(output/'last.pt')

    print(f'{len(dataset.episodes)} train episodes; held-out dataset indices {cfg["data"]["validation_episodes"]}; '
          f'limit {total_updates} updates across {epochs} epochs ({updates_per_epoch} batches/epoch)', flush=True)
    for epoch in range(step//updates_per_epoch, epochs):
        generator = torch.Generator().manual_seed(cfg['seed']+epoch)
        loader = DataLoader(dataset, batch_size=tc['batch_size'], shuffle=True,
            num_workers=tc['num_workers'], pin_memory=True, persistent_workers=False,
            generator=generator)
        skip = step % updates_per_epoch
        model.train(); epoch_losses = []
        progress = tqdm(loader,desc=f'Epoch {epoch+1}/{epochs}',unit='batch',
                        dynamic_ncols=True,disable=not args.progress)
        for batch_index, batch in enumerate(progress):
            if batch_index < skip:continue
            optimizer.zero_grad(set_to_none=True)
            batch = device_batch(batch, tc['device'])
            # The official trainer uses FP32, without AMP or gradient clipping.
            loss, _ = model.compute_loss(batch)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite iDP3 loss')
            loss.backward()
            optimizer.step(); scheduler.step(); ema_update.step(model)
            step += 1; epoch_losses.append(loss.item())
            elapsed = time.monotonic()-started
            if args.progress:
                progress.set_postfix(loss=f'{loss.item():.6f}',step=f'{step}/{total_updates}',refresh=False)
            if step % tc['log_every'] == 0 or args.smoke_test:
                writer.add_scalar('train/loss', loss.item(), step)
                writer.add_scalar('train/learning_rate', scheduler.get_last_lr()[0], step)
                writer.add_scalar('system/updates_per_second', (step-first_step)/elapsed, step)
                writer.add_scalar('system/peak_gpu_gib', torch.cuda.max_memory_allocated()/2**30, step)
                message=(f'Epoch {epoch+1}/{epochs}; step {step}/{total_updates}: '
                         f'loss={loss.item():.6f}; updates/s={(step-first_step)/elapsed:.2f}')
                if args.progress:tqdm.write(message)
                else:print(message,flush=True)
            if tc.get('save_every_steps') and step % tc['save_every_steps'] == 0:save()
            if step >= limit:break
        progress.close()
        writer.add_scalar('train/epoch_loss', np.mean(epoch_losses), step)
        writer.add_scalar('train/epoch', epoch+1, step)
        # Match the repository's epoch-0/100/200/300 action reconstruction
        # diagnostic. It evaluates training sequences, not the held-out tests.
        if epoch % tc['validate_every_epochs'] == 0 and not args.smoke_test:
            print(f'Epoch {epoch+1}: running action-reconstruction diagnostic...',flush=True)
            ema.eval(); errors=[]
            with torch.inference_mode():
                for diagnostic_batch in loader:
                    diagnostic_batch=device_batch(diagnostic_batch,tc['device'])
                    predicted=ema.predict_action(diagnostic_batch['obs'])['action_pred']
                    errors.append(torch.nn.functional.mse_loss(predicted,diagnostic_batch['action']).item())
            writer.add_scalar('train/action_mse_sum',sum(errors),step)
            writer.add_scalar('train/action_mse_mean',np.mean(errors),step)
            del diagnostic_batch,predicted
        if epoch % tc['checkpoint_every_epochs'] == 0 or step >= limit:save()
        if args.evaluate_every_epochs and (epoch+1)%args.evaluate_every_epochs==0 and not args.smoke_test:
            save()
            optimizer.zero_grad(set_to_none=True)
            from evaluate_epoch import evaluate_milestone
            evaluate_milestone(output,epoch+1,step,args.config or ROOT/'config.yaml',args.run_name,writer)
        save_json(output/'status.json', {'status': 'smoke_complete' if args.smoke_test else 'complete' if step >= total_updates else 'training',
            'step': step, 'total_updates': total_updates, 'epoch': epoch+1,
            'last_loss': loss.item(), 'elapsed_seconds': time.monotonic()-started,
            'updates_per_second': (step-first_step)/elapsed,
            'peak_gpu_gib': torch.cuda.max_memory_allocated()/2**30})
        writer.flush()
        if step >= limit:break
    # Verify that a saved checkpoint reloads and produces finite live actions.
    from model import load_checkpoint
    observation = {key: value[:1].detach() for key, value in batch['obs'].items()}
    del model, ema, optimizer, ema_update, scheduler, loss, batch, loader
    torch.cuda.empty_cache()
    restored, _ = load_checkpoint(output/'last.pt')
    with torch.inference_mode():prediction = restored.predict_action(observation)['action']
    assert prediction.shape == (1, cfg['policy']['action_steps'], 16)
    assert torch.isfinite(prediction).all()
    save_json(output/'inference_check.json', {'shape': list(prediction.shape), 'checkpoint_reload': True,
        'training_seconds': time.monotonic()-started, 'peak_gpu_gib': torch.cuda.max_memory_allocated()/2**30})
    writer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config'); parser.add_argument('--run-name')
    parser.add_argument('--max-steps',type=int,help='Override optimizer update budget; also sets cosine schedule duration')
    parser.add_argument('--smoke-test', action='store_true')
    checkpoint_mode = parser.add_mutually_exclusive_group()
    checkpoint_mode.add_argument('--resume')
    checkpoint_mode.add_argument('--init-checkpoint', help='Fine-tune a new run from EMA weights and normalization')
    parser.add_argument('--progress',action='store_true',help='Show a terminal batch progress bar with epoch, loss and total updates')
    parser.add_argument('--evaluate-every-epochs',type=int,default=0,
                        help='Pause for four reserved-size physical rollouts every N completed epochs')
    args = parser.parse_args()
    if args.evaluate_every_epochs<0:parser.error('Evaluation interval must be nonnegative')
    if args.run_name is None:args.run_name = 'idp3_smoke' if args.smoke_test else 'idp3_g2_head54_v1'
    run(args)
