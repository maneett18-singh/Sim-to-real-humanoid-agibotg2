"""GR00T N1.7 custom embodiment: 14 G2 arm joints and two grippers at 30 Hz."""
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig,
)

JOINT_GROUPS = ["left_arm", "right_arm", "left_gripper", "right_gripper"]
g2_config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["head", "wrist_left", "wrist_right"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=JOINT_GROUPS),
    "action": ModalityConfig(
        delta_indices=list(range(16)),
        modality_keys=JOINT_GROUPS,
        action_configs=[
            ActionConfig(
                # Parquet contains absolute targets. GR00T computes arm deltas
                # relative to the current measured state; do not pre-delta them.
                rep=ActionRepresentation.RELATIVE if "arm" in group else ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            )
            for group in JOINT_GROUPS
        ],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}
register_modality_config(g2_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
