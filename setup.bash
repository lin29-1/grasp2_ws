#!/usr/bin/env bash
# =============================================================================
# grasp2_ws 环境激活脚本
# 每个需要运行 ros2 / colcon 的终端都先执行:
#   source /path/to/grasp2_ws/setup.bash
#
# 作用：
#   1. 加载 ROS2（默认 jazzy，可用 ROS_DISTRO 覆盖）；
#   2. 加载本工作空间 install/setup.bash；
#   3. 导出 GRASP2_WS，节点据此定位 models/weights/calib/third_party；
#   4. 把内置 pyAgxArm SDK 加入 PYTHONPATH，不要求全局 pip 安装 SDK。
# =============================================================================
GRASP2_WS="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export GRASP2_WS
export LC_NUMERIC=en_US.UTF-8

case $- in *u*) _G2_HAD_U=1 ;; *) _G2_HAD_U=0 ;; esac
set +u

if [[ -f "/opt/ros/${ROS_DISTRO:-jazzy}/setup.bash" ]]; then
  source "/opt/ros/${ROS_DISTRO:-jazzy}/setup.bash"
fi
if [[ -f "$GRASP2_WS/install/setup.bash" ]]; then
  source "$GRASP2_WS/install/setup.bash"
else
  echo "[grasp2_ws] 尚未编译，请先: cd $GRASP2_WS && colcon build" >&2
fi

# 内置 SDK 源码直接参与 import；新电脑无需联网安装 pyAgxArm。
_SDK="$GRASP2_WS/third_party/pyAgxArm"
case ":${PYTHONPATH:-}:" in
  *":$_SDK:"*) ;;
  *) export PYTHONPATH="$_SDK${PYTHONPATH:+:$PYTHONPATH}" ;;
esac

[[ "$_G2_HAD_U" == 1 ]] && set -u
unset _G2_HAD_U _SDK
