#!/usr/bin/env bash
# =============================================================================
# 停止 grasp2_ws 启动的节点（不会动机械臂；不会停止其他工作空间进程）
# =============================================================================
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pkill -f "ros2 launch grasp2_demo demo.launch.py" 2>/dev/null || true
pkill -f "$WS/install/" 2>/dev/null || true
echo "已请求停止 grasp2_ws 节点。"
