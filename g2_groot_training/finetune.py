"""Official N1.7 training pipeline, with explicit local TensorBoard integration."""
import argparse,json,os,shutil,subprocess,sys
from pathlib import Path
import yaml
from checkpoint_inputs import prepare_checkpoint
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--dry-run',action='store_true');p.add_argument('--allow-parallel-dp3',action='store_true');p.add_argument('--smoke-test',action='store_true',help='Run two optimizer updates in a separate output directory');args=p.parse_args()
    cfg=yaml.safe_load((ROOT/'config.yaml').read_text());repo=(ROOT/cfg['repo']).resolve();tc=cfg['training']
    revision=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    if revision!=cfg['repo_revision']:raise ValueError('Unexpected upstream source revision')
    sys.path.insert(0,str(repo));sys.path.insert(0,str(ROOT))
    import g2_config
    from gr00t.configs.base_config import get_default_config
    from gr00t.data.embodiment_tags import EmbodimentTag
    config=get_default_config().load_dict({'data':{'download_cache':False,'datasets':[{
        'dataset_paths':[str(ROOT/cfg['train_data'])],'embodiment_tag':EmbodimentTag.NEW_EMBODIMENT.value,'mix_ratio':1.0}]}})
    model=config.model;train=config.training
    for key in ['tune_llm','tune_visual','tune_projector','tune_diffusion_model']:setattr(model,key,tc[key])
    model.load_bf16=tc['load_bf16'];model.reproject_vision=False;model.model_name='nvidia/Cosmos-Reason2-2B'
    model.backbone_trainable_params_fp32=True;model.use_relative_action=True
    # Native head/wrist aspect ratios differ. Use upstream square padding so
    # the processor can stack views without stretching the camera images.
    model.letter_box_transform=cfg['images']['letter_box_transform']
    train.start_from_checkpoint=str(prepare_checkpoint(ROOT,cfg));train.output_dir=str(ROOT/cfg['output'])
    train.global_batch_size=tc['micro_batch_size'];train.gradient_accumulation_steps=tc['accumulation_steps']
    train.num_gpus=1;train.deepspeed_stage=0;train.optim=tc['optimizer'];train.use_wandb=False
    train.bf16=True;train.eval_strategy='no';train.logging_steps=10
    for key in ['max_steps','learning_rate','warmup_ratio','save_steps','save_total_limit','save_only_model','gradient_checkpointing']:setattr(train,key,tc[key])
    if args.smoke_test:
        train.max_steps=2;train.logging_steps=1;train.output_dir += '_smoke'
    train.dataloader_num_workers=tc['workers'];config.data.shard_size=128;config.data.num_shards_per_epoch=1000;config.data.episode_sampling_rate=1.0
    config.validate()
    summary={'source_revision':revision,'train_episodes':50,'validation_episodes':4,'embodiment':'NEW_EMBODIMENT','inputs':['head RGB','left wrist RGB','right wrist RGB','16-D joints/grippers','language'],
       'base_model':train.start_from_checkpoint,'output':train.output_dir,'letter_box_transform':model.letter_box_transform,'load_bf16':model.load_bf16,'optimizer':train.optim,'micro_batch':train.global_batch_size,'effective_batch':train.global_batch_size*train.gradient_accumulation_steps,'max_steps':train.max_steps,'GPU_batch_verified':False}
    (ROOT/'setup_checks.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
    if args.dry_run:return
    if shutil.disk_usage(ROOT).free<tc['minimum_free_disk_gb']*1e9:raise RuntimeError('Need at least 25 GB free before GR00T training; no files were deleted.')
    # Do not contend with the active DP3 collection/training/evaluation job.
    state=ROOT.parent/'g2_dp3_training/multiview_status.json'
    if state.exists() and json.loads(state.read_text()).get('status')=='running' and not args.allow_parallel_dp3:raise RuntimeError('DP3 is still running. Use --allow-parallel-dp3 for explicitly requested shared GPU execution.')
    if Path(train.output_dir).exists():raise FileExistsError('Use a new output directory for a new fine-tune')
    from transformers.integrations import TensorBoardCallback
    import gr00t.experiment.experiment as experiment
    class LocalTensorBoardTrainer(experiment.Gr00tTrainer):
        def __init__(self,*a,**kw):
            kw['args'].logging_dir=str(Path(train.output_dir)/'tensorboard')
            if args.smoke_test:kw['args'].save_strategy='no'
            super().__init__(*a,**kw);self.add_callback(TensorBoardCallback());self.add_callback(MemoryReport())
    from transformers import TrainerCallback
    class MemoryReport(TrainerCallback):
        def on_train_end(self,arguments,state,control,**kw):
            import torch
            report={'optimizer_updates':state.global_step,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30}
            (Path(arguments.output_dir)/'gpu_memory.json').write_text(json.dumps(report,indent=2)+'\n')
            print('GPU memory report:',json.dumps(report),flush=True)
    experiment.Gr00tTrainer=LocalTensorBoardTrainer
    experiment.run(config)
if __name__=='__main__':main()
