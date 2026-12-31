#!/usr/bin/env bash
# =============================================================================
# 停止 grasp2_ws 启动的节点（不会动机械臂；不会停止其他工作空间进程）
#
# 注意：camera_container / move_group / robot_state_publisher 是用 /opt/ros 下的
# 可执行文件启动的（不在 $WS/install 里），只 pkill "$WS/install/" 抓不到，
# 会残留并占着相机设备锁（Device lock is held by another process）→ 下次启动
# 相机打不开。这里按命名空间把它们一起收掉。
# =============================================================================
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pkill -f "ros2 launch grasp2_demo demo.launch.py" 2>/dev/null || true
pkill -f "$WS/install/" 2>/dev/null || true
pkill -f "component_container.*__ns:=/grasp2_camera" 2>/dev/null || true
pkill -f "move_group.*__ns:=/grasp2" 2>/dev/null || true
pkill -f "robot_state_publisher.*__ns:=/grasp2" 2>/dev/null || true
pkill -f "rviz2.*grasp2.rviz" 2>/dev/null || true
sleep 2
# 仍未退出的强杀
for pat in "ros2 launch grasp2_demo demo.launch.py" \
           "component_container.*__ns:=/grasp2_camera" \
           "move_group.*__ns:=/grasp2" \
           "robot_state_publisher.*__ns:=/grasp2" \
           "rviz2.*grasp2.rviz"; do
    if pgrep -f "$pat" >/dev/null 2>&1; then
        pkill -9 -f "$pat" 2>/dev/null || true
    fi
done
echo "已请求停止 grasp2_ws 节点。"
