# AgiBot G2 Sim-to-Real Bin Lifting

This project uses synthetic demonstrations to train the AgiBot G2 to grasp a bin with both hands, lift it **20 cm**, and hold it level. It includes Isaac Sim scenes and motion controllers, data collection and training scripts, closed-loop evaluation, and a GDK bridge for testing π₀.₅ with live observations from the physical G2.

## Workflow

1. **Build the scene.** Set up the G2, tabletop, bin and cameras in Isaac Sim. The calibrated warehouse uses a 71.5 cm tabletop and the measured grasp height. Seeded randomization varies the scene across demonstrations. [Calibrated warehouse scene](g2_pi05/warehouse_real_matched.usda)
2. **Collect demonstrations.** The cuMotion workflow tracks a grasp frame for each gripper, checks alignment before closing, and uses simulated contact for the lift. The point-cloud generator has a separate cuRobo workflow for loaded bins.
3. **Export and train.** RGB workflows pair synchronized head and wrist images with measured joint states and commanded actions. Point-cloud workflows pair depth-derived XYZ points with state and action arrays. Each training directory documents its dataset format and checkpoint configuration.
4. **Evaluate.** Run the trained policy from live simulated observations. Use camera previews and measured contact, lift height, tilt, and hold stability to diagnose failures. The π₀.₅ bridge supports read-only predictions and shadow runs with real G2 telemetry.

## Repository map

| Directory | What it contains |
| --- | --- |
| [`g2_cumotion`](g2_cumotion/) | G2 URDF/XRDF configurations, bimanual goal tracking, and grasp-and-lift examples. |
| [`g2_pi05`](g2_pi05/README.md) | Calibrated warehouse scenes, RGB data generation, LeRobot export, π₀.₅ LoRA fine-tuning, simulation evaluation, and the GDK bridge. |
| [`g2_act_training`](g2_act_training/README.md) | ACT training and held-out rollouts using RGB and measured joints. |
| [`g2_dp3_training`](g2_dp3_training/README.md) | Original 3D Diffusion Policy training, point-cloud preparation, and rollout tools. |
| [`g2_idp3_data_generation`](g2_idp3_data_generation/README.md) | Grouped demonstrations that vary bin family, geometry, mass, and pose, with HDF5 and Zarr exports. |
| [`g2_idp3_training`](g2_idp3_training/README.md) | Improved 3D Diffusion Policy training and evaluation. See also the [grouped training workflow](g2_idp3_training/GROUPED_TRAINING.md). |
| [`g2_groot_training`](g2_groot_training/README.md) | GR00T fine-tuning with a G2 embodiment and three RGB camera views. |
| [`g2_idp3_isaaclab`](g2_idp3_isaaclab/RESIDUAL_RL.md) | Parallel Isaac Lab rollouts and residual PPO with optional self-imitation. |

## Start with one simulated demonstration

Use a Linux workstation with an NVIDIA GPU, an Isaac Sim container with cuMotion, and the local G2, bin, and warehouse assets referenced by the USD layers. GPU container runs require Docker with NVIDIA GPU support. The [π₀.₅ setup guide](g2_pi05/README.md) covers the Python environment and model access. Review the project scripts for machine-specific paths before running on a new workstation.

From the repository root, set `ISAAC_IMAGE` to your cuMotion-enabled image and `LEROBOT_PYTHON` to the Python executable in your LeRobot environment, then run:

```bash
cd g2_pi05
bash generate_sample.sh warehouse_real_matched.usda cumotion_samples/warehouse_demo
```

The output contains the motion trace, rendered camera frames, and a `lerobot/` dataset. Check `collection.log` for grasp and lift diagnostics and `render.log` for camera capture. Once you have a training dataset, follow the [π₀.₅ training and evaluation guide](g2_pi05/README.md) for LoRA training, TensorBoard, and in-distribution and out-of-distribution rollouts.

## Local assets and outputs

The repository tracks project code, configuration, and text USD layers. Simulator and upstream checkouts, large assets, datasets, trained weights, rollout videos, and logs live outside version control. Some USD layers reference local assets that must be provisioned before the scene can open. See [`.gitignore`](.gitignore) for the tracked workspace layout and output exclusions.
