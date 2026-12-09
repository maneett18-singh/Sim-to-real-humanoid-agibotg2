"""Official open-loop evaluation using the four held-out G2 episodes."""
from pathlib import Path
import sys,yaml,tyro
ROOT=Path(__file__).resolve().parent
cfg=yaml.safe_load((ROOT/'config.yaml').read_text());sys.path.insert(0,str((ROOT/cfg['repo']).resolve()))
import g2_config
from gr00t.eval.open_loop_eval import ArgsConfig,main
if __name__=='__main__':
    default=ArgsConfig(dataset_path=str(ROOT/cfg['validation_data']),embodiment_tag='NEW_EMBODIMENT',
        model_path=str(ROOT/cfg['output']/f"checkpoint-{cfg['training']['max_steps']}"),
        traj_ids=[0,1,2,3],execution_horizon=8,steps=400,save_plot_path=str(ROOT/'outputs/open_loop'))
    main(tyro.cli(ArgsConfig,default=default))
