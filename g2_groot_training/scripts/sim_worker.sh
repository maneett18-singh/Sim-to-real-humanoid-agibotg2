#!/bin/bash
set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMBA_NUM_THREADS=8
export ISAAC_PATH=/isaac-sim ROS_DISTRO=jazzy ROS_CMD_DISTRO=jazzy ROS_LOCALHOST_ONLY=1
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp OMNI_KIT_ALLOW_ROOT=1
export LD_LIBRARY_PATH="/isaac-sim/exts/isaacsim.ros2.core/jazzy/lib:${LD_LIBRARY_PATH:-}"
worker=$1
shift
exec /workspaces/isaaclab_arena/submodules/IsaacLab/isaaclab.sh -p "$worker" "$@"
