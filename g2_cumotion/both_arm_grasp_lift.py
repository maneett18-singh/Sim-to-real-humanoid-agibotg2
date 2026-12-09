"""Approach, grasp, and lift the bin 10 cm in Isaac Sim."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

PREGRASP_ABOVE_RIM_M = 0.05
DESCENT_S = 2.5
LIFT_M = 0.10
LIFT_S = 6.0
POSITION_TOLERANCE_M = 0.02
ANGLE_TOLERANCE_DEG = 12.0
MIN_CONTACT_N = 0.25
CONTACT_SETTLE_S = 0.6


class BinContacts:
    """Read PhysX contact reports without creating a tensor contact view."""

    def __init__(self, stage, bin_prim):
        self.stage = stage
        self.bin_prim = bin_prim
        self.path = str(bin_prim.GetPath())
        self.impulses = {}
        self.subscription = None
        self.layer = None

    def __enter__(self):
        from omni.physics.core import get_physics_simulation_interface
        from pxr import PhysxSchema, Sdf, Usd

        self.layer = Sdf.Layer.CreateAnonymous("g2_grasp_contact.usda")
        self.stage.GetSessionLayer().subLayerPaths.insert(0, self.layer.identifier)
        try:
            with Usd.EditContext(self.stage, self.layer):
                PhysxSchema.PhysxContactReportAPI.Apply(self.bin_prim).CreateThresholdAttr().Set(0.0)
            self.subscription = get_physics_simulation_interface().subscribe_physics_contact_report_events(
                self.record,
            )
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        if self.subscription is not None:
            self.subscription.unsubscribe()
        if self.layer is not None:
            self.stage.GetSessionLayer().subLayerPaths.remove(self.layer.identifier)

    def record(self, headers, data, _anchors):
        from omni.physics.core import ContactEventType
        from pxr import PhysicsSchemaTools

        for event in headers:
            pair = tuple(sorted((event.collider0, event.collider1)))
            if event.type == ContactEventType.CONTACT_LOST:
                self.impulses.pop(pair, None)
                continue
            first, second = (str(PhysicsSchemaTools.intToSdfPath(i)) for i in (event.actor0, event.actor1))
            pad = second if first == self.path else first if second == self.path else ""
            side = next((i for i, prefix in enumerate(("/genie/gripper_l_", "/genie/gripper_r_"))
                         if pad.startswith(prefix) and ("_inner_link" in pad or "_outer_link" in pad)), None)
            if side is None:
                continue
            begin = event.contact_data_offset
            impulse = 0.0
            for i in range(begin, begin + event.num_contact_data):
                value = data[i].impulse
                impulse += np.linalg.norm((value[0], value[1], value[2]))
            self.impulses[pair] = (side, impulse)

    def force_per_hand(self, dt):
        forces = np.zeros(2)
        for side, impulse in self.impulses.values():
            forces[side] += impulse / dt
        return forces


def read_pose(prim):
    xyz, quat = prim.get_world_poses()
    return xyz.numpy().reshape(3).copy(), quat.numpy().reshape(4).copy()


def above(pose, height):
    xyz, quat = pose
    return xyz + np.array([0., 0., height]), quat


def ease(value):
    u = min(1.0, max(0.0, value))
    return u**3 * (10 - 15*u + 6*u*u)


class GraspSequence:
    def __init__(self, helper, world, bin_height, bin_obstacles, contacts, hands, markers, grip_ids,
                 common, pregrasp_offset_m):
        self.helper = helper
        self.world = world
        self.bin_height = bin_height
        self.bin_obstacles = bin_obstacles
        self.contacts = contacts
        self.hands = hands
        self.markers = markers
        self.grip_ids = grip_ids
        self.blend_orientation = common["blend_orientation"]
        self.approach_time = common["SMOOTH_APPROACH_S"]
        self.pregrasp_offset_m = pregrasp_offset_m
        self.initial = {tool: read_pose(hand) for tool, hand in hands.items()}
        self.grasp = None
        self.lift_start = None
        self.phase = "approach"
        self.phase_start = 0.0
        self.contact_since = None
        self.contact_lost_at = None
        self.loss_details = None
        self.initial_bin_height = bin_height()

    def desired(self, tool, elapsed):
        age = elapsed - self.phase_start
        if self.phase == "approach":
            start, start_quat = self.initial[tool]
            goal, goal_quat = above(read_pose(self.markers[tool]), self.pregrasp_offset_m)
            u = ease(age / self.approach_time)
            return start + u*(goal-start), self.blend_orientation(start_quat, goal_quat, u)
        if self.phase in ("descend", "close"):
            height = self.pregrasp_offset_m * (1 - ease(age / DESCENT_S)) if self.phase == "descend" else 0.0
            return above(self.grasp[tool], height)
        return above(self.lift_start[tool], LIFT_M * ease(age / LIFT_S))

    def target_pose(self, tool, _marker, elapsed):
        import warp as wp

        xyz, quat = self.desired(tool, elapsed)
        return wp.array(xyz.reshape(1, 3), dtype=wp.float32), wp.array(quat.reshape(1, 4), dtype=wp.float32)

    def reached(self, elapsed):
        threshold = np.cos(np.deg2rad(ANGLE_TOLERANCE_DEG) / 2)
        for tool, hand in self.hands.items():
            xyz, quat = read_pose(hand)
            goal, target_quat = self.desired(tool, elapsed)
            if np.linalg.norm(xyz - goal) > POSITION_TOLERANCE_M or abs(np.dot(quat, target_quat)) < threshold:
                return False
        return True

    def enter(self, phase, elapsed, status):
        self.phase, self.phase_start = phase, elapsed
        self.helper._follow_status = status

    def lift_details(self, elapsed, forces):
        bin_cm = 100 * (self.bin_height() - self.initial_bin_height)
        commanded_cm = 100 * LIFT_M * ease((elapsed - self.phase_start) / LIFT_S)
        details = [f"{self.phase}: commanded rise {commanded_cm:.1f} cm, bin rise {bin_cm:.1f} cm"]
        for side, tool, force in zip(("left", "right"), self.hands, forces):
            actual, _ = read_pose(self.hands[tool])
            target, _ = self.desired(tool, elapsed)
            error_cm = 100 * np.linalg.norm(actual - target)
            details.append(f"{side} contact {force:.2f} N, hand error {error_cm:.1f} cm")
        return ", ".join(details)

    def step(self, elapsed, dt):
        import warp as wp

        age = elapsed - self.phase_start
        if self.phase == "approach":
            if age >= self.approach_time and self.reached(elapsed):
                self.grasp = {tool: read_pose(marker) for tool, marker in self.markers.items()}
                # Allow contact with the bin in the planner from here onward.
                # The physical bin and finger colliders still generate contact.
                self.world.update_obstacle_enables(
                    self.bin_obstacles, wp.array([False] * len(self.bin_obstacles), dtype=wp.bool),
                )
                self.enter("descend", elapsed, "Both hands at pre-grasp. Descending to the rim.")
            elif age >= self.approach_time + 8.0:
                raise RuntimeError("Both hands could not reach pre-grasp. Check the goal positions and wrist angles.")
        elif self.phase == "descend":
            if age >= DESCENT_S and self.reached(elapsed):
                self.enter("close", elapsed, "At the rim. Closing both grippers.")
            elif age >= DESCENT_S + 6.0:
                raise RuntimeError("Both hands could not reach the grasp markers. Check finger placement at the rim.")
        else:
            forces = self.contacts.force_per_hand(dt)
            touching = np.all(forces >= MIN_CONTACT_N)
            if self.phase == "close":
                if not touching:
                    self.contact_since = None
                elif self.contact_since is None:
                    self.contact_since = elapsed
                elif elapsed - self.contact_since >= CONTACT_SETTLE_S:
                    # Freeze the measured world poses before the bin moves.
                    self.lift_start = {tool: read_pose(hand) for tool, hand in self.hands.items()}
                    self.enter(
                        "lift", elapsed,
                        f"Both grips stable (left {forces[0]:.2f} N, right {forces[1]:.2f} N). "
                        f"Lifting {100 * LIFT_M:.0f} cm over {LIFT_S:g} s.",
                    )
                if self.phase == "close" and age >= 4.0:
                    raise RuntimeError(f"Bin grasp failed. Left/right contact forces: {forces.round(2)} N.")
            else:
                if touching:
                    self.contact_lost_at = None
                elif self.contact_lost_at is None:
                    self.contact_lost_at = elapsed
                    self.loss_details = self.lift_details(elapsed, forces)
                elif elapsed - self.contact_lost_at >= 0.4:
                    raise RuntimeError(
                        f"Grasp fell below {MIN_CONTACT_N:.2f} N per hand for 0.4 s. "
                        f"At first drop: {self.loss_details}. "
                        f"At stop: {self.lift_details(elapsed, forces)}."
                    )
                if self.phase == "lift" and age >= LIFT_S + 1.0:
                    height = self.bin_height() - self.initial_bin_height
                    if abs(height - LIFT_M) > 0.01:
                        raise RuntimeError(f"Measured bin lift was {100 * height:.1f} cm. Expected 10 cm.")
                    self.phase = "hold"
                    self.helper._follow_status = f"Measured bin lift: {100 * height:.1f} cm. Holding."
        if self.phase in ("close", "lift", "hold"):
            return np.zeros(2, dtype=np.float32), self.grip_ids
        return None


def setup_sequence(common, stage, obstacles, *, container_path=None, grasp_below_rim_m=0.0,
                   sequence_runner=None):
    from isaacsim.core.experimental.prims import XformPrim
    from omni.physx import get_physx_interface
    from pxr import UsdPhysics

    bin_prim = stage.GetPrimAtPath(container_path or common["CONTAINER_PATH"])
    body = UsdPhysics.RigidBodyAPI(bin_prim)
    if not body or not body.GetRigidBodyEnabledAttr().Get() or body.GetKinematicEnabledAttr().Get():
        raise RuntimeError(f"{bin_prim.GetPath()} needs an enabled dynamic rigid body.")
    bin_path = bin_prim.GetPath()
    bin_obstacles = [str(p.GetPath()) for p in obstacles if p.GetPath().HasPrefix(bin_path)]
    if not bin_obstacles:
        raise RuntimeError("The bin needs registered colliders for the approach.")
    physics = get_physx_interface()
    pregrasp_offset_m = PREGRASP_ABOVE_RIM_M + grasp_below_rim_m

    def bin_height():
        pose = physics.get_rigidbody_transformation(str(bin_path))
        if not pose["ret_val"]:
            raise RuntimeError("PhysX could not read the bin pose.")
        return float(pose["position"].z)

    bin_height()

    async def run(follow_goals, helper, articulation, base_link, binding, goals, stage_is_current):
        hands = {tool: XformPrim(f"/genie/{tool}") for _, tool, _ in goals}
        markers = {tool: marker for _, tool, marker in goals}
        grip_ids = articulation.get_dof_indices(list(common["GRIPPER_JOINTS"]))
        contacts = BinContacts(stage, bin_prim)
        sequence = GraspSequence(
            helper, binding.get_world_interface(), bin_height, bin_obstacles, contacts, hands, markers,
            grip_ids, common, pregrasp_offset_m,
        )
        helper._follow_status = (
            f"Approaching {100 * pregrasp_offset_m:g} cm above the grasp markers with both grippers open."
        )
        with contacts:
            if sequence_runner is not None:
                return await sequence_runner(sequence, follow_goals, helper, articulation, base_link,
                                              binding, goals, stage_is_current)
            await follow_goals(
                helper, articulation, base_link, binding, goals, True, stage_is_current,
                target_pose=sequence.target_pose, extra_targets=sequence.step,
            )

    return run


def start(folder):
    import runpy

    common = runpy.run_path(str(Path(folder) / "both_arm_follow.py"))
    common["start_follow"](folder, start_pose=True, sequence_factory=partial(setup_sequence, common))


def main():
    from run_g2_left_arm import send_code
    from run_g2_wall_plan import wait_for_follow

    argparse.ArgumentParser(description=__doc__).parse_args()
    script = Path(__file__).resolve()
    output = send_code(f"""
import runpy
scope = runpy.run_path({str(script)!r})
scope["start"]({str(script.parent)!r})
""")
    if output:
        print(output, end="", flush=True)
    wait_for_follow(send_code, "Grasp-and-lift running in Isaac Sim. Press Ctrl+C to stop.")


if __name__ == "__main__":
    main()
