# G2 residual PPO and self-imitation

Run from `physical_ai/g2_idp3_isaaclab`. The runner uses the existing Arena image and the frozen epoch-300 iDP3 checkpoint. PhysX defaults to CPU for this launcher, RTX renders the depth, and iDP3 and PPO run on CUDA. Training runs headless.

```bash
bash run.sh --rl train --smoke --num-envs 4 --self-imitation --output outputs/rl_smoke
bash residual_suite.sh outputs/rl_benchmark
```

The suite runs nominal PPO warmup, forks matched mild and full curricula with and without self-imitation, then evaluates both and frozen iDP3 under four matched profiles. Edit the `suite` section of `residual_config.json` to change the stage lengths and seeds. The suite writes `comparison.json` and an overview video for each evaluation. Training uses both bin families. The PPO holdout uses eight existing reference scenes, including the smaller NVIDIA push scene. These scenes are held out from PPO, and the original iDP3 checkpoint may already have seen them. The first suite uses four holdout scenes per profile and reserved evaluation seeds.

To resume an individual training stage, start a new output directory from the previous `residual.pt`. The optimizer, replay buffer, and PPO update count are restored. Simulated episodes restart at their reset states.

```bash
bash run.sh --rl train --profile full --num-envs 4 --updates 32 --seed 44 \
  --self-imitation --residual outputs/rl_benchmark/ppo_sil_mild/residual.pt \
  --output outputs/rl_benchmark/ppo_sil_retry

bash run.sh --rl evaluate --profile backward --num-envs 4 --seed 9101 \
  --residual outputs/rl_benchmark/ppo_sil/residual.pt \
  --output outputs/rl_backward_check
```

For a frozen-iDP3 evaluation, omit `--residual`. Each run writes `simulate.log`, config, metrics, and either a training checkpoint or an evaluation video. During training, watch the active stage with `tail -F outputs/rl_benchmark/warmup/simulate.log`. To see TensorBoard logs:

```bash
../g2_dp3_training/.venv/bin/tensorboard --logdir outputs/rl_benchmark
```

Edit `residual_config.json` or pass a copy with `--rl-config`. `nominal` uses the selected scenes as authored. `mild` scales offset, physics, and sensor perturbations to half strength. `full` uses the configured ranges. Forward and backward profiles isolate the reference push from other perturbations. Camera and appearance parameters are set when each scene is created. Physics, reset pose, sensor noise, and actuator parameters are randomized at episode reset. A single reset moves the bin and its contents together, then lets physics settle them.

The residual receives cached frozen iDP3 features, measured joints, current iDP3 target, previous applied command, and timing. It adjusts 14 arm targets by up to 0.03 rad each. The existing joint limits and target slew limit apply afterward. iDP3 supplies the two gripper commands. Simulation-only pose and contact measurements feed the critic, reward, and evaluation checks. The replay loss is enabled after warmup when the buffer has successful episodes.

Randomization ranges are starting assumptions in simulation. Calibrate them with camera and actuator measurements before using the policy on a real G2.
