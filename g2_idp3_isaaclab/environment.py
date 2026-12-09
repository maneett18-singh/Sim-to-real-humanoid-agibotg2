"""Vectorized G2 loaded-bin scene for policy evaluation and future RL."""
import json

import h5py
import numpy as np
import torch
from pathlib import Path
from pxr import Sdf, Usd, UsdGeom, UsdPhysics
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.sim import CollisionPropertiesCfg, CuboidCfg, PreviewSurfaceCfg, SimulationCfg, SimulationContext, UsdFileCfg
from isaaclab.sim.spawners.wrappers import MultiUsdFileCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.renderers import IsaacRtxRendererCfg
from isaaclab_physx.sim.schemas import PhysxCollisionPropertiesCfg

ROOT = Path(__file__).resolve().parent.parent
NS = "{ENV_REGEX_NS}"
GRIPS = ["idx41_gripper_l_outer_joint1", "idx81_gripper_r_outer_joint1"]
INNER_GRIPS = ["idx31_gripper_l_inner_joint1", "idx71_gripper_r_inner_joint1"]
FINGERS = [
    "gripper_l_inner_link4", "gripper_l_outer_link4",
    "gripper_r_inner_link4", "gripper_r_outer_link4",
]
DT = 1 / 60
# Recordings and geometry helpers use wxyz; Isaac Lab 3 uses Warp's xyzw.
RECORDED_TO_LAB = [0, 1, 2, 4, 5, 6, 3]
LAB_TO_RECORDED = [0, 1, 2, 6, 3, 4, 5]


def tensor(value):
    return value if isinstance(value, torch.Tensor) else value.torch


def build_workshop(reference, output, index=0):
    """Reference the original USD, with one shared ground plane for all clones."""
    filename = output / f"workshop_{index:02d}.usda"
    stage = Usd.Stage.CreateNew(str(filename))
    root = UsdGeom.Xform.Define(stage, "/Workshop").GetPrim()
    stage.SetDefaultPrim(root)
    root.GetReferences().AddReference(str(reference / "scene.usda"))
    root.CreateAttribute("g2:variantIndex", Sdf.ValueTypeNames.Int, custom=True).Set(index)
    stage.OverridePrim("/Workshop/Ground").SetActive(False)
    # Keep the authored tabletop for the camera and use a Lab-spawned
    # primitive collision shape for each clone's support surface.
    UsdPhysics.CollisionAPI(stage.OverridePrim("/Workshop/Table")).CreateCollisionEnabledAttr(False)
    stage.GetRootLayer().Save()
    return filename


class LoadedBinEnvironments:
    """A physics and sensor interface with slice-based resets and 30 Hz control."""

    def __init__(self, reference, output, num_envs, device, variants=None, *, render_rgb=True, configure_cameras=None):
        from geometry import mesh_boundary

        references = [Path(variant["reference"]) for variant in variants] if variants else [reference]
        samples = [json.loads((folder / "sample.json").read_text()) for folder in references]
        initial_states = [json.loads((folder / "initial_state.json").read_text()) for folder in references]
        self.sample = samples[0]
        self.validation = json.loads((reference / "config.json").read_text())["validation"]
        self.initial = initial_states[0]
        self.calibration = json.loads((reference / "camera_calibration.json").read_text())
        with h5py.File(reference / "motion.hdf5") as motion:
            names = motion["joint_names"].asstr()[:].tolist()
            self.arm_names = motion["arm_joint_names"].asstr()[:].tolist()
            self.part_names = motion["part_names"].asstr()[:].tolist()
        initial_joint_maps = []
        for folder, state in zip(references, initial_states, strict=True):
            with h5py.File(folder / "motion.hdf5") as motion:
                assert motion["joint_names"].asstr()[:].tolist() == names, f"Joint order differs in {folder}"
                assert motion["part_names"].asstr()[:].tolist() == self.part_names, f"Part order differs in {folder}"
            initial_joint_maps.append(dict(zip(names, state["joints"], strict=True)))
        # A PhysX recording can overshoot the 45-degree stop by roundoff.
        # Isaac Lab validates the initial pose before the runtime reset clamp.
        for joints in initial_joint_maps:
            for name in GRIPS:
                joints[name] = float(np.clip(joints[name], 0., np.pi / 4 - 1e-4))
            for name in INNER_GRIPS:
                joints[name] = float(np.clip(joints[name], -np.pi / 4 + 1e-4, 0.))
        vertices = np.load(reference.parents[1] / "runtime/assets/part_sim_m.npz")["vertices"]
        self.part_boundary = mesh_boundary(vertices)
        self.device = device
        self.num_envs = num_envs
        self.sim = SimulationContext(SimulationCfg(dt=DT, render_interval=2, device=device,
                                                     physics=PhysxCfg()))
        # Identical scenes can share parsed physics schemas. Mixed workshops
        # have different bin collider geometry and need independent parsing.
        cfg = InteractiveSceneCfg(num_envs=num_envs, env_spacing=6.5,
                                  replicate_physics=len(references) == 1, filter_collisions=True)
        cfg.ground = AssetBaseCfg(
            prim_path="/World/Ground",
            spawn=CuboidCfg(size=(40., 40., .05), collision_props=CollisionPropertiesCfg(),
                            visual_material=PreviewSurfaceCfg(diffuse_color=tuple(self.sample["floor_color"]))),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0., 0., -.025)),
            collision_group=-1,
        )
        workshop_files = [str(build_workshop(folder, output, i)) for i, folder in enumerate(references)]
        workshop = (MultiUsdFileCfg(usd_path=workshop_files) if len(workshop_files) > 1
                    else UsdFileCfg(usd_path=workshop_files[0]))
        cfg.workshop = AssetBaseCfg(prim_path=f"{NS}/Workshop", spawn=workshop)
        obstacles = json.loads((reference / "obstacles.json").read_text())
        tabletop = next(item for item in obstacles if item["name"] == "Table")
        cfg.table_support = AssetBaseCfg(
            prim_path=f"{NS}/TableSupport",
            spawn=CuboidCfg(size=tuple(tabletop["dims"]), visible=False,
                            collision_props=PhysxCollisionPropertiesCfg(contact_offset=.001, rest_offset=0.)),
            init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(tabletop["position"])),
        )
        self.robot_path = f"{NS}/G2"
        cfg.robot = ArticulationCfg(
            prim_path=self.robot_path,
            spawn=UsdFileCfg(
                usd_path=str(ROOT / "GenieSimAssets/robot/G2_omnipicker/robot_fix.usda"),
                activate_contact_sensors=True,
            ),
            init_state=ArticulationCfg.InitialStateCfg(pos=(-.71, 0., 0.), joint_pos=initial_joint_maps[0]),
            actuators={
                "arm_body_head": ImplicitActuatorCfg(
                    joint_names_expr=[r"idx0[1-5]_body_joint.*", r"idx1[1-3]_head_joint.*", *self.arm_names],
                    stiffness=None, damping=None,
                ),
                "gripper": ImplicitActuatorCfg(joint_names_expr=GRIPS, stiffness=0., damping=None,
                                               joint_effort_limit=10.),
            },
            soft_joint_pos_limit_factor=1.,
        )
        bin_path = f"{NS}/Workshop/LoadedBin"
        cfg.bin = RigidObjectCfg(prim_path=bin_path, spawn=None)
        for index, name in enumerate(self.part_names):
            setattr(cfg, f"part_{index}", RigidObjectCfg(prim_path=f"{NS}/Workshop/Parts/{name}", spawn=None))
        for index, name in enumerate(FINGERS):
            setattr(cfg, f"finger_{index}", ContactSensorCfg(
                prim_path=f"{self.robot_path}/{name}", filter_prim_paths_expr=[bin_path],
            ))
        width, height = self.calibration["resolution"]
        cfg.head = CameraCfg(prim_path=f"{self.robot_path}/head_link3/head_front_Camera",
                             spawn=None, width=width, height=height,
                             data_types=["distance_to_image_plane", "rgb"] if render_rgb else ["distance_to_image_plane"],
                             renderer_cfg=IsaacRtxRendererCfg(), update_period=0.)
        self.scene = InteractiveScene(cfg)
        if configure_cameras is not None:
            configure_cameras(self.scene, self.calibration)
        self.sim.reset()
        self.robot = self.scene["robot"]
        self.camera = self.scene["head"]
        layout = [int(self.scene.stage.GetPrimAtPath(f"{path}/Workshop")
                      .GetAttribute("g2:variantIndex").Get()) for path in self.scene.env_prim_paths]
        if variants and sorted(layout) != list(range(num_envs)):
            raise RuntimeError(f"Unexpected workshop variant assignment: {layout}")
        self.references = [references[i] for i in layout]
        self.samples = [samples[i] for i in layout]
        self.initials = [initial_states[i] for i in layout]
        self.starting_poses = np.array([s["bin_pose"] for s in self.initials])
        self.reset_joints = tensor(self.robot.data.default_joint_pos).clone()
        for env_id, variant in enumerate(layout):
            for name, value in initial_joint_maps[variant].items():
                self.reset_joints[env_id, self.robot.joint_names.index(name)] = value
        self.reset_poses = torch.tensor(
            [[s["bin_pose"], *s["part_poses"]] for s in self.initials], device=device, dtype=torch.float32,
        )[..., RECORDED_TO_LAB]
        if variants:
            (output / "active_scene_variants.json").write_text(
                json.dumps([variants[i] for i in layout], indent=2) + "\n")
        self.arm_ids = [self.robot.joint_names.index(name) for name in self.arm_names]
        self.grip_ids = [self.robot.joint_names.index(name) for name in GRIPS]
        self.all_ids = torch.arange(num_envs, device=device)
        self.elapsed = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.last_arm = torch.zeros((num_envs, 14), device=device)
        self.reset(self.all_ids)
        center = tensor(self.scene.env_origins).mean(dim=0).tolist()
        self.sim.set_camera_view(tuple(np.array(center) + [1., -2., 13. if num_envs > 1 else 3.]),
                                 tuple(np.array(center) + [0., 0., .7]))

    def reset(self, ids):
        self.scene.reset(ids)
        joints = self.reset_joints[ids].clone()
        limits = tensor(self.robot.data.soft_joint_pos_limits)[ids]
        joints = torch.maximum(torch.minimum(joints, limits[..., 1]), limits[..., 0])
        self.robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=ids)
        self.robot.set_joint_position_target(joints, env_ids=ids)
        self.robot.set_joint_velocity_target(torch.zeros_like(joints), env_ids=ids)
        self.last_arm[ids] = joints[:, self.arm_ids]
        self.elapsed[ids] = 0
        for index, name in enumerate(["bin", *(f"part_{i}" for i in range(len(self.part_names)))]):
            asset = self.scene[name]
            pose = self.reset_poses[ids, index].clone()
            pose[:, :3] += tensor(self.scene.env_origins)[ids]
            asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
            asset.write_root_velocity_to_sim(torch.zeros((len(ids), 6), device=self.device), env_ids=ids)

    def state(self):
        joints = tensor(self.robot.data.joint_pos)
        grips = (joints[:, self.grip_ids] / (np.pi / 4)).clamp(0., 1.)
        return torch.cat((joints[:, self.arm_ids], grips), dim=1)

    def step(self, actions, *, render=True):
        limits = tensor(self.robot.data.soft_joint_pos_limits)[:, self.arm_ids]
        target = torch.maximum(torch.minimum(actions[:, :14], limits[..., 1]), limits[..., 0])
        target = torch.maximum(torch.minimum(target, self.last_arm + .06), self.last_arm - .06)
        opened = actions[:, 14:] >= .5
        grip_pos = tensor(self.robot.data.joint_pos)[:, self.grip_ids]
        efforts = torch.where(opened, 10., 10. + 2. * grip_pos.abs())
        self.robot.set_joint_position_target(target, joint_ids=self.arm_ids)
        self.robot.set_joint_velocity_target(torch.zeros_like(target), joint_ids=self.arm_ids)
        self.robot.write_joint_effort_limit_to_sim(efforts, joint_ids=self.grip_ids)
        self.robot.set_joint_velocity_target(torch.where(opened, 40., -5.), joint_ids=self.grip_ids)
        self.last_arm[:] = target
        for substep in range(2):
            self.scene.write_data_to_sim()
            self.sim.step(render=render and substep == 1)
            self.scene.update(DT)
        self.elapsed += 1
        return torch.cat((target, opened.float()), dim=1)

    def measurements(self):
        bins = tensor(self.scene["bin"].data.root_link_pose_w).cpu().numpy()[:, LAB_TO_RECORDED]
        parts = np.stack([tensor(self.scene[f"part_{i}"].data.root_link_pose_w).cpu().numpy()[:, LAB_TO_RECORDED]
                          for i in range(len(self.part_names))], axis=1)
        forces = []
        for i in range(4):
            matrix = tensor(self.scene[f"finger_{i}"].data.normal_force_matrix_w)
            forces.append(matrix.norm(dim=-1).sum(dim=(1, 2)))
        contact = torch.stack((forces[0] + forces[1], forces[2] + forces[3]), dim=1)
        bins[:, :3] -= tensor(self.scene.env_origins).cpu().numpy()
        parts[..., :3] -= tensor(self.scene.env_origins).cpu().numpy()[:, None]
        return bins, parts, contact.cpu().numpy()


def verify_lens(stage, camera_path, calibration):
    camera = stage.GetPrimAtPath(camera_path)
    prefix = "omni:lensdistortion:opencvPinhole:"
    for attr, expected in calibration["authored_lens"].items():
        if not attr.startswith(prefix) or attr.endswith("imageSize"):
            continue
        actual = camera.GetAttribute(attr).Get()
        # Some Kit builds omit the optional thin-prism coefficients from
        # the USD schema. Unauthored coefficients have zero distortion.
        if actual is None and attr[len(prefix):] in {"s1", "s2", "s3", "s4"} and expected == 0.:
            continue
        if actual is None or not np.isclose(actual, expected, atol=1e-5):
            raise RuntimeError(f"Head camera calibration mismatch at {attr}: {actual} vs {expected}")
