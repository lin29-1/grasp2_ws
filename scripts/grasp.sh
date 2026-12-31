#!/usr/bin/env bash
# =============================================================================
# 手动触发一次抓取（/grasp2/trigger）
# 前提：demo.launch.py 正在运行，视觉状态为 OK（目标已发布）。
# 安全模式 allow_motion=false 时也可以用本脚本，arm_node 只打印 dry-run 规划。
# =============================================================================
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$WS/setup.bash"

echo "视觉状态: $(timeout 4 ros2 topic echo --once /grasp2/vision_status 2>/dev/null | awk '/^data:/{print $2}')"
echo "执行状态: $(timeout 4 ros2 topic echo --once /grasp2/exec_state 2>/dev/null | awk '/^data:/{print $2}')"
echo "dry_run : $(ros2 param get /grasp2/arm_node dry_run 2>/dev/null || echo unknown)"
echo "moveit  : $(ros2 param get /grasp2/arm_node use_moveit 2>/dev/null || echo unknown)"
echo "plan_only: $(ros2 param get /grasp2/arm_node plan_only 2>/dev/null || echo unknown)"
ros2 topic pub --once /grasp2/trigger std_msgs/msg/Empty '{}'
echo "已触发。请观察 arm_node 日志与 RViz。"
