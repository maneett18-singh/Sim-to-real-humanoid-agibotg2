"""Episode randomization for the simulated G2 residual policy."""
import copy
import json

import numpy as np
import torch

from environment import tensor
from optics import optical_rays


class Randomization:
    def __init__(self, config, profile, seed, count, output, *, smoke=False):
        self.cfg, self.profile, self.output = config, profile, output
        self.strength = {"nominal": 0., "mild": .5, "full": 1., "forward": 0., "backward": 0.}[profile]
        if smoke:
            self.strength = 1.
        self.rng = [np.random.default_rng([seed, i, 119]) for i in range(count)]
        self.floor_rng = np.random.default_rng([seed, 319])
        self.camera_rng = [np.random.default_rng([seed, i, 219]) for i in range(count)]
        self.rays = []
        self.records = [{} for _ in range(count)]
        self.noise = np.zeros(count)
        self.dropout = np.zeros(count)
        self.delay = np.zeros(count, dtype=int)
        self.push_force = np.zeros(count)
        self.push_frame = np.zeros(count, dtype=int)
        self.bias = np.zeros((count, 14), dtype=np.float32)
        self.smoke = smoke

    def configure_cameras(self, scene, nominal):
        from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade
        from PIL import Image
        from scene import material

        rows = []
        if self.strength:
            floor = scene.stage.GetPrimAtPath("/World/Ground")
            floor_color = self.floor_rng.uniform(.18, .48, 3)
            mat = material(scene.stage, "/World/ResidualFloorMaterial", floor_color, .82)
            UsdShade.MaterialBindingAPI.Apply(floor).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
        for i, path in enumerate(scene.env_prim_paths):
            rng = self.camera_rng[i]
            calibration = copy.deepcopy(nominal)
            offset = rng.uniform(-1, 1, 3) * self.cfg["camera_position_m"] * self.strength
            angles = rng.uniform(-1, 1, 3) * self.cfg["camera_angle_deg"] * self.strength
            focal = 1 + rng.uniform(-1, 1) * self.cfg["focal_fraction"] * self.strength
            if self.strength:
                prim = scene.stage.GetPrimAtPath(path + "/G2/head_link3/head_front_Camera")
                camera = UsdGeom.Camera(prim)
                xform = UsdGeom.Xformable(prim)
                xform.AddTranslateOp(opSuffix="residualDR").Set(Gf.Vec3d(*offset))
                xform.AddRotateXYZOp(opSuffix="residualDR").Set(Gf.Vec3f(*angles))
                lens = "omni:lensdistortion:opencvPinhole:"
                for j, name in enumerate(("fx", "fy")):
                    calibration["K"][j][j] *= focal
                    prim.GetAttribute(lens + name).Set(calibration["K"][j][j])
                camera.GetFocalLengthAttr().Set(camera.GetFocalLengthAttr().Get() * focal)

                light = UsdLux.RectLight(scene.stage.GetPrimAtPath(path + "/Workshop/AreaLight"))
                intensity = float(rng.uniform(*self.cfg["light_intensity"]))
                temperature = float(rng.uniform(*self.cfg["light_temperature_k"]))
                light.CreateIntensityAttr().Set(intensity)
                light.CreateEnableColorTemperatureAttr().Set(True)
                light.CreateColorTemperatureAttr().Set(temperature)
                light_angle = rng.uniform(-1, 1, 3) * self.cfg["light_angle_deg"] * self.strength
                UsdGeom.Xformable(light).AddRotateXYZOp(opSuffix="residualDR").Set(Gf.Vec3f(*light_angle))
                for name, targets in {
                    "Bin": ["LoadedBin/Visual"],
                    "Table": ["Table"],
                    "Parts": ["Parts"],
                    "Background": ["BackWall", "SideWall0", "SideWall2"],
                }.items():
                    color = rng.uniform(.12, .85, 3)
                    roughness = float(rng.uniform(.25, .85))
                    mat = material(scene.stage, f"{path}/ResidualMaterials/{name}", color, roughness)
                    # Procedural weave or speckle, bounded in size and seeded per scene.
                    uv = np.indices((64, 64))
                    pattern = ((uv[0] // 8 + uv[1] // 8) % 2) * .20 if rng.integers(2) else rng.uniform(0, .22, (64, 64))
                    image = (255 * np.clip(color * (.78 + pattern[..., None]), 0, 1)).astype(np.uint8)
                    filename = self.output / f"texture_{i:02d}_{name}.png"
                    Image.fromarray(image).save(filename)
                    reader = UsdShade.Shader.Define(scene.stage, f"{mat.GetPath()}/UV")
                    reader.CreateIdAttr("UsdPrimvarReader_float2")
                    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
                    texture = UsdShade.Shader.Define(scene.stage, f"{mat.GetPath()}/Color")
                    texture.CreateIdAttr("UsdUVTexture")
                    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(filename)))
                    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
                    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
                    UsdShade.Shader.Get(scene.stage, f"{mat.GetPath()}/Surface").GetInput("diffuseColor").ConnectToSource(
                        texture.ConnectableAPI(), "rgb")
                    for target in targets:
                        target_prim = scene.stage.GetPrimAtPath(f"{path}/Workshop/{target}")
                        if target_prim:
                            UsdShade.MaterialBindingAPI.Apply(target_prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
            rows.append({"offset_m": offset.tolist(), "angle_deg": angles.tolist(), "focal_scale": focal, "K": calibration["K"]})
            self.rays.append(optical_rays(calibration))
        (self.output / "camera_randomization.json").write_text(json.dumps(rows, indent=2))

    def initialize(self, env):
        import warp as wp

        self.env = env
        self.fifo = torch.zeros((env.num_envs, self.cfg["delay_frames"] + 1, 16), device=env.device)
        self.poses = env.reset_poses.clone()
        self.arm_limits = tensor(env.robot.data.soft_joint_pos_limits)[:, env.arm_ids].clone()
        self.damping = tensor(env.robot.data.joint_damping)[:, env.arm_ids].clone()
        self.friction = [tensor(getattr(env.robot.data, field))[:, env.arm_ids].clone()
                         for field in ("joint_friction_coeff", "joint_dynamic_friction_coeff", "joint_viscous_friction_coeff")]
        self.assets = [env.scene["bin"], *(env.scene[f"part_{i}"] for i in range(len(env.part_names)))]
        self.defaults = [(tensor(obj.data.body_mass).clone(), tensor(obj.data.body_inertia).clone(),
                          wp.to_torch(obj.root_view.get_material_properties()).clone()) for obj in self.assets]

    def reset(self, ids):
        import warp as wp

        env, cfg = self.env, self.cfg
        index = ids.cpu().numpy()
        env.reset_poses[ids] = self.poses[ids]
        if self.strength:
            mass_scales, friction_scales, bounce, joint_scales, insets = [], [], [], [], []
            for i in index:
                rng = self.rng[i]
                yaw = np.deg2rad(rng.uniform(-1, 1) * cfg["bin_yaw_deg"] * self.strength)
                shift = rng.uniform(-1, 1, 2) * cfg["bin_translation_m"] * self.strength
                p = env.reset_poses[i]
                mat = torch.as_tensor([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]],
                                      dtype=p.dtype, device=p.device)
                p[:, :2] = (p[:, :2] - p[0, :2]) @ mat.T + p[0, :2] + p.new_tensor(shift)
                x, y, z, w = p[:, 3:].T.clone()
                c, s = np.cos(yaw/2), np.sin(yaw/2)
                p[:, 3:] = torch.stack((c*x-s*y, c*y+s*x, c*z+s*w, c*w-s*z), dim=-1)
                mass = 1 + rng.uniform(-1, 1, len(self.assets)) * self.strength * np.r_[
                    cfg["bin_mass_fraction"], [cfg["part_mass_fraction"]] * (len(self.assets)-1)]
                friction = 1 + rng.uniform(-1, 1) * self.strength * cfg["friction_fraction"]
                restitution = rng.uniform(0, cfg["restitution_max"]) * self.strength
                mass_scales.append(mass)
                friction_scales.append(friction)
                bounce.append(restitution)
                joint_scales.append(rng.uniform(-1, 1, (2, 14)) * self.strength)
                insets.append(rng.uniform(0, np.deg2rad(cfg["arm_limit_inset_deg"]), 14) * self.strength)
                self.noise[i] = rng.uniform(*cfg["depth_noise_m"]) * self.strength
                self.dropout[i] = rng.uniform(0, cfg["dropout_fraction"]) * self.strength
                self.bias[i] = rng.uniform(-1, 1, 14) * cfg["joint_reading_bias_rad"] * self.strength
                self.delay[i] = int(rng.integers(round(cfg["delay_frames"]*self.strength) + 1))
                self.records[i] = {"mass_scales": mass.tolist(), "friction_scale": friction, "restitution": restitution,
                                   "delay_frames": int(self.delay[i]), "depth_noise_m": self.noise[i],
                                   "dropout": self.dropout[i], "bin_shift_m": shift.tolist(), "bin_yaw_rad": yaw}
            if self.smoke:
                self.delay[index] = np.asarray(index) % (cfg["delay_frames"] + 1)
            for j, (obj, (mass, inertia, material)) in enumerate(zip(self.assets, self.defaults, strict=True)):
                scale = mass.new_tensor(np.asarray(mass_scales)[:, j])
                obj.set_masses_index(masses=mass[ids] * scale[:, None], env_ids=ids)
                obj.set_inertias_index(inertias=inertia[ids] * scale[:, None, None], env_ids=ids)
                values = wp.to_torch(obj.root_view.get_material_properties()).clone()
                values[index, :, :2] = material[index, :, :2] * values.new_tensor(friction_scales)[:, None, None]
                orig = material[index, :, 2]
                values[index, :, 2] = torch.where(orig < 0, orig, values.new_tensor(bounce)[:, None])
                cpu_ids = ids.to(device="cpu", dtype=torch.int32).contiguous()
                obj.root_view.set_material_properties(wp.from_torch(values), wp.from_torch(cpu_ids))
            damping, friction = np.asarray(joint_scales).transpose(1, 0, 2)
            d = self.damping[ids] * (1 + self.damping.new_tensor(damping) * cfg["joint_damping_fraction"])
            env.robot.write_joint_damping_to_sim_index(damping=d, joint_ids=env.arm_ids, env_ids=ids)
            f = 1 + self.damping.new_tensor(friction) * cfg["joint_friction_fraction"]
            static, dynamic, viscous = (base[ids] * f for base in self.friction)
            zero_friction = self.friction[0][ids] == 0
            static += zero_friction * torch.relu(f-1) * .3
            env.robot.write_joint_friction_coefficient_to_sim_index(
                joint_friction_coeff=static, joint_dynamic_friction_coeff=dynamic,
                joint_viscous_friction_coeff=viscous, joint_ids=env.arm_ids, env_ids=ids)
            inset = self.arm_limits.new_tensor(np.asarray(insets))
            limits = self.arm_limits[ids] + torch.stack((inset, -inset), dim=-1)
            env.robot.write_joint_position_limit_to_sim_index(limits=limits, joint_ids=env.arm_ids, env_ids=ids)

        for i in index:
            rng = self.rng[i]
            self.push_force[i] = 0.
            if self.profile in ("forward", "backward"):
                self.push_force[i] = cfg["evaluation_push_n"] * (1 if self.profile == "forward" else -1)
                self.push_frame[i] = round(cfg["evaluation_push_time_s"] * 30)
            elif self.strength and rng.random() < cfg["push_probability"] * self.strength:
                self.push_force[i] = rng.choice([-1., 1.]) * rng.uniform(*cfg["training_push_n"])
                self.push_frame[i] = round(rng.uniform(*cfg["training_push_time_s"]) * 30)
            self.records[i].update(delay_frames=int(self.delay[i]), push_n=self.push_force[i],
                                   push_frame=int(self.push_frame[i]))

        self.assets[0].permanent_wrench_composer.reset(env_ids=ids)
        env.reset(ids)
        opened = torch.ones((len(ids), 2), device=env.device)
        self.fifo[ids] = torch.cat((env.last_arm[ids], opened), dim=1)[:, None]

    def command(self, requested, active):
        env = self.env
        self.fifo[:, 1:] = self.fifo[:, :-1].clone()
        noisy = requested.clone()
        if self.strength:
            noise = np.stack([rng.normal(0, self.cfg["command_noise_rad"] * self.strength, 14)
                              for rng in self.rng])
            noisy[:, :14] += requested.new_tensor(noise)
        noisy[~active, :14] = env.last_arm[~active]
        noisy[~active, 14:] = 1.
        self.fifo[:, 0] = noisy
        delayed = self.fifo[env.all_ids, torch.as_tensor(self.delay, device=env.device)]
        delayed[~active, :14] = env.last_arm[~active]
        delayed[~active, 14:] = 1.
        return delayed

    def push(self, elapsed, active):
        mask = active & (self.push_force != 0) & (elapsed >= self.push_frame) & (elapsed < self.push_frame + self.cfg["push_frames"])
        forces = torch.zeros((len(mask), 1, 3), device=self.env.device)
        forces[:, 0, 0] = forces.new_tensor(self.push_force * mask)
        composer = self.assets[0].permanent_wrench_composer
        composer.reset()
        if mask.any():
            composer.add_forces_and_torques(forces, torch.zeros_like(forces), is_global=True)
        return mask
