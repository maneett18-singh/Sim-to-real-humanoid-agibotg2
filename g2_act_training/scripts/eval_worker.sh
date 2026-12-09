#!/bin/bash
set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export ISAAC_PATH=/isaac-sim
export ROS_DISTRO=jazzy ROS_CMD_DISTRO=jazzy ROS_LOCALHOST_ONLY=1
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp OMNI_KIT_ALLOW_ROOT=1
export LD_LIBRARY_PATH="/isaac-sim/exts/isaacsim.ros2.core/jazzy/lib:${LD_LIBRARY_PATH:-}"
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec /workspaces/isaaclab_arena/submodules/IsaacLab/isaaclab.sh -p "$script_dir/../sim_evaluate.py" "$@"
