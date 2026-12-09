# G2 iDP3 synthetic-data generator

Generate new, contact-based demonstrations of lifting a loaded bin 20 cm.
This separate project uses the existing Isaac Sim/cuRobo runtime and read-only
G2/CAD/NVIDIA assets. It does not change ACT, DP3, iDP3 training or previous data.

## Grouped collection: ten scenarios, 100 successes

`scenario_groups` in `config.yaml` defines ten named groups, each requiring
**five original-bin and five NVIDIA-bin** successes. The common ranges continue
to vary independently unless overridden by the group:

| ID | Group's primary constraint |
|---|---|
| `center` | X=6 cm, Y=0, ±0.5 cm jitter on both |
| `left` / `right` | Y=+4 / −4 cm, ±0.5 cm jitter; X retains common range |
| `closer` / `farther` | X=2 / 10 cm, ±0.5 cm jitter; Y retains common range |
| `smaller_lower` | Hand span and height independently 0.85–0.95× |
| `wider_taller` | Hand span and height independently 1.05–1.15× |
| `lighter` / `heavier` | Empty-bin mass 0.5–0.9 / 1.6–2.0 kg |
| `higher_approach` | 18 cm pre-grasp clearance instead of the normal 10 cm |

World +X points farther from the robot; +Y points toward its left. These ten
groups total 100 episodes, 50 per bin type. All positions are metres in the
configuration. Unspecified geometry, yaw, parts, mass, arm/head starts, clutter
and depth noise retain their common ranges. The other horizontal bin dimension
remains 39.6 cm; hand span and height are independently randomized.

```bash
bash scripts/generate.sh --grouped --seed 42 \
  --output datasets/grouped_100 --preview-every 10
```

The total is derived from the groups. Optional `--num-demos` must agree with
that total. Change per-group `episodes` to an even count to retain equal family
quotas. The default budget is 25 attempts per family per group, 500 globally for
the standard 100-episode run; `--max-attempts` can impose a smaller global cap.
Exhausted families remain short and other families/groups continue. Quotas are
never transferred or filled using the earlier pilot. A partial batch exports
its accepted data but exits unsuccessfully and reports its shortfall.

Grouped `--preview-every 10` always preserves the first successful preview of
**each family in each group**, plus periodic previews. Thus NVIDIA previews are
not lost through the alternating family order. Set 0 to disable all previews.

Current staged pipeline: `run_grouped_pipeline.py` validates four separate
episodes (center and higher approach, both bin types), verifies actual
end-of-approach TCP positions, then starts `datasets/grouped_100`. Those validation
episodes are in `datasets/grouped_preflight` and are not counted toward the 100.
No policies are retrained. Do not start a duplicate run while it is active.

```bash
watch -n 5 cat grouped_pipeline_status.json
tail -n 15 logs/grouped_pipeline.log
cat datasets/grouped_100/group_summary.json
```

Each accepted HDF5 records `scenario_id` and `bin_family`; `sample.json` also
records approach clearance. `grasps.json` includes actual pre-grasp targets.
Zarr attributes `episode_scenarios` and `episode_bin_families` align with episode
boundaries without changing policy inputs, action timing or existing array keys.
The manifest and `group_summary.json` show each family's quota, attempts,
rejections, measured variation ranges, durations, preview links and final storage.
`check_groups.py` tests quotas, override isolation, coordinate signs, stable
seeding, exhaustion and recovery after an atomic episode rename.

Resume with the same command plus `--resume`; the complete scenario configuration
must match. Successful episodes are recovered even if a stop occurred after
directory rename but before manifest update. Original ungrouped commands remain
supported, and reserved outer-size test configurations remain excluded.

## Generate and monitor

```bash
cd /home/administrator/Maneet/physical_ai/g2_idp3_data_generation
bash scripts/generate.sh --num-demos 5 --seed 42 --output datasets/my_pilot --preview-every 1
```

`--num-demos` counts **physically successful, captured episodes**, not attempts.
The accepted sequence alternates original/NVIDIA: five successes require three
original bins and two NVIDIA bins. A failed NVIDIA sample cannot be replaced by
an original bin. Default maximum attempts is five times the demonstration count.
If that limit is reached, the command exits unsuccessfully and reports the
shortfall without relaxing contact, containment or lift requirements.

Options: `--config FILE`, `--resume`, `--dry-run`, `--max-attempts N`, and
`--preview-every N`. Preview every episode with 1, disable video with 0, or use
10 to preview periodically in bulk collection. `--dry-run` builds no scenes or
files and launches no Docker processes. Use a new output directory for a new run.

To resume an interrupted batch, repeat its command with `--resume`, keeping the
same config, seed and demonstration count. Previously accepted episodes remain.
An interrupted unfinished attempt is logged as rejected; its seed is preserved.
A new attempt uses the next seed. Source assets and working runtime stay unchanged.

The completed five-demo integration benchmark is `datasets/pilot_5_v4`:
five successes in 19 attempts, 953.4 seconds total (15 min 53 sec), including
rejected-attempt time, capture, previews and export.

```bash
watch -n 5 cat datasets/pilot_5_v4/manifest.json
tail -n 15 datasets/pilot_5_v4/worker.log
cat datasets/pilot_5_v4/benchmark.json
```

Do not run a second generator against the same output. A host lock prevents
concurrent writers. One simulator process handles all attempts in each session.
Preview and point capture occur only after an episode passes physics checks.

## How to adjust this dataset

Edit `config.yaml` before launching a new output directory. Units are metres,
kilograms, degrees and seconds.

| Configuration | Meaning / current default |
|---|---|
| `bin.span_scale_range` | Width **between the hands**, 0.85–1.15 times 59.4 cm |
| `bin.height_scale_range` | Independently scale 22 cm height by 0.85–1.15 |
| `bin.xy_variation_m` | Table-plane bin placement ±5 cm per axis |
| `bin.yaw_variation_deg` | Orientation offset ±10°; start upright |
| `bin.mass_range_kg` | Empty-bin mass 0.5–2 kg, independent of geometry |
| `parts.count` | Uniform 1–8 original CAD parts |
| `parts.mass_kg` | Each part's mass, 0.04 kg |
| `robot_start.arm_variation_deg` | Independent arm-joint variation ±5°, collision checked |
| `robot_start.head_variation_deg` | Physical head-joint variation ±3°, fixed during a demo |
| `clutter.count`, `size_m`, `clearance_m` | 0–3 boxes, 5–12 cm, outside a 10 cm manipulation clearance |
| `depth_noise.std_m` | Per-episode optical-depth noise: 0.5–2 mm standard deviation |
| `depth_noise.quantization_m` | Depth quantization, 1 mm |
| `depth_noise.dropout_fraction` | Random missing measurements, 0–2% |
| `task.lift_height_m` | Lift target, 0.2 m; update validation ranges if intentionally changing task |
| `task.grasp_x_offset_m` | Proven baseline offset −0.06 m, preserved in logical-bin coordinates |
| `task.grasp_pitch_deg` | Baseline wrist pitch −5° |
| `task.grasp_below_rim_m` | Grasp depth below the actual scaled rim, 3 cm |

Both bin families start from equivalent overall dimensions: 59.4 cm between
hands, 39.6 cm in the other horizontal direction, 22 cm high. Their native axes
and origins differ. Geometry metadata defines a logical frame with long-X,
short-Y, and bottom-Z; world grasps compose the measured asset pose with this
frame and the geometry-specific wall centres. This avoids using fixed CAD
dimensions for NVIDIA collision checking or containment. The other horizontal
dimension remains fixed; only hand span and height vary.

Scaling affects visuals and colliders. Mass is explicitly sampled and assigned,
and inertia is computed from the scaled colliders. Parts keep their original
dimensions. Collision-free part placement is sampled within the scaled cavity,
then allowed to settle physically. World bin Z is derived from its bottom bounds
so the bin rests on the 0.745 m tabletop. Sampled bin mass and positive inertia
are checked against actual physics values and saved in `mass_properties.json`.

Appearance and lighting are fixed by the depth-focused sampler. Their legacy
configuration sections support the reused scene-building functions; they do not
provide appearance augmentation in this mode. Camera mounting/lenses, torso and
base, friction, joint limits and gripper controls retain the working setup.
Depth corruption approximates measurement imperfections; it is not calibrated
to a specific physical sensor.

## Data flow and outputs

```text
Sample scene → Geometry-aware grasps/cuRobo → Physics validation
             → Paused replay/head capture → HDF5 + Zarr + preview
```

Physics advances at 60 Hz and numeric observations/actions are recorded at 30 Hz.
Approach planning and Cartesian IK are executed once per segment, with collision
and continuity checks retained. There is no per-frame replanning, high-sample
path tracing, wrist rendering, bin parenting, fixed-joint grasp or object pose
teleportation during physical execution. Offline replay restores measured poses
only for synchronized capture.

Each accepted `episodes/episode_XXXXXX` contains:

- `episode.hdf5`: original numeric joint/velocity/action/contact/TCP/bin/part/phase
  keys plus `observation/point_cloud` (noisy) and `observation/point_cloud_clean`.
  Both point arrays have shape `(frames, 4096, 3)` in optical camera coordinates:
  X right, Y down, Z forward, metres.
- `motion.hdf5`: the smaller physical trajectory before head capture.
- `sample.json`, `config.json`, `scene.usda`, actual mass/inertia, grasp targets,
  camera calibration, per-frame camera poses, physics and replay validation.
- `head.mp4` when requested, plus three depth/point-cloud snapshots and their
  lens-aware depth reprojection checks. Full-resolution depth is not retained
  for every frame, and no wrist videos are produced.

`dataset.zarr` preserves the existing iDP3 keys: `data/point_cloud`, `state`,
`action`, `timestamp`, `camera_pose`, and `meta/episode_ends`, with an additional
clean-point array. State/actions remain 16-D: seven left arm joints, seven right
arm joints, left gripper, right gripper. Arm commands are absolute radians;
grippers use 0 closed/1 open. Targets retain the existing next-command alignment,
repeating the final target at the terminal frame. Variable part counts remain
in episode HDF5 with stable identifiers. This generator exports data; it does
not automatically modify the current 54-demo training experiment or retrain it.

`heldout_scenarios.json` reserves the outer size bands 0.80–0.85 and 1.15–1.20
with four deterministic scenario definitions. These are not collected in the
five-demo pilot. Since both bin geometries are now used for collection, future
tests are unseen configurations, not unseen bin geometry. The existing tests
and their original training dataset remain unchanged.

## Checks and timing

Run the short CPU setup check with:

```bash
../g2_dp3_training/.venv/bin/python check_setup.py
```

It verifies baseline grasp recovery, both USD scene builds, scale/axis mapping,
seeded sampling, plain-float legacy YAML, reserved size separation and depth
noise preserving rays without changing clean points. Simulator validation keeps
the existing 19–21.5 cm lift, <5° tilt, <5 mm drift, both-hand sustained contact,
containment, tracking and unintended-collision requirements. Replay poses and
timestamps must align; previews are fully decoded using ffprobe's frame count.

`benchmark.json` reports success/failure count by family, rejection reasons,
total session wall time including startup and rejected attempts, per-episode
duration, planning/collection/capture timings, preview I/O/finalization, export
and disk usage. Preview timing is part of capture time; planning is also included
in the enclosing motion-collection duration, so these fields are not additive.
Prior-session timing is retained on resume. No numeric speedup is claimed against
the old three-camera path-traced generator because its output workload differs.

Earlier `pilot_5`, `pilot_5_v2`, and `pilot_5_v3` directories are retained
development runs documenting integration failures. They are not a successful
five-demo benchmark and must not be presented as one.

The generator uses the existing `g2_dp3_training/.venv` on the host and
`geniesim-autocollect-isaac6:accessible` for simulation. No dependency packages
are installed or changed. Adapted collector/planner/scene/validation code comes
from the local Genie Sim synthetic G2 generator; sensor capture and Ruckig
loading fixes come from the existing iDP3/DP3 integration. Genie Sim runtime
files retain their upstream license notices. Asset and implementation hashes
are stored in each batch's `provenance.json`.
# Recovery planning for unfinished quotas

`recovery_planner.yaml` contains explicit profiles for farther/original,
smaller_lower/original, wider_taller/original, and heavier/nvidia only. Enable
them on a resumed batch with `--recovery-planner recovery_planner.yaml`.
Completed episodes are skipped. Object dimensions, placement distributions,
mass/friction, joint limits, and physical validation thresholds do not change.

The recovery planner explores distinct IK seeds, checks the complete descent
and lift for each arm configuration before executing, and then plans a
collision-aware approach to the selected configuration. It can vary the grasp
offset/pitch and pregrasp clearance within the documented profile. It retains
the 0.15-radian local IK continuity check and validates all executed commands
and recorded joint states. The heavier-bin profile uses a slower lift, longer
finger settling, and at most 15 mm of contact-based height correction.

Each attempt records `recovery_planning.json` (including rejected candidate
paths), the actual selected `grasps.json`, and optional `lift_feedback.json`.
The batch manifest stores the profile contents and hash. A preflight pass is
only a planning check: acceptance still requires the unchanged physical lift,
tilt, drift, contact, containment and tracking checks, followed by head capture.

The profile's `joint_limit_headroom_rad` optionally reduces the IK range; it is
zero by default because the working wider-bin grasps need that range.
`wrist_stop_backoff_rad` backs only the final wrist targets 0.005 radians off
their stops, then recomputes target velocities and rechecks the command paths.
This avoids loaded-arm tracking pressing the wrist against a hard stop.
The physical validator retains the original limits. `use_successful_joint_seeds` adds
arm postures from accepted episodes of the same scenario/family as IK guesses;
it does not execute their recorded commands. Seed sources are saved in
`recovery_seed_sources.json`. Local IK first tries one seed and falls back to
multiple seeds, with a 120-second search budget per scene.

