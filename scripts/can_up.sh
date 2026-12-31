#!/usr/bin/env bash
# =============================================================================
# 激活 Piper 的 USB-CAN 模块（每次开机/重插后执行一次，需要 sudo）
# 用法: bash scripts/can_up.sh [can0]
# 官方参数: 波特率 1Mbps / restart-ms 0 / tx_queue_len 10
# =============================================================================
set -euo pipefail
CAN="${1:-can0}"
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if ! command -v ethtool >/dev/null || ! command -v candump >/dev/null; then
  echo "缺工具，请先: sudo apt install -y can-utils ethtool" >&2
  exit 1
fi

if ip link show "$CAN" >/dev/null 2>&1; then
  state="$(ip -details link show "$CAN")"
  qlen="$(cat "/sys/class/net/$CAN/tx_queue_len")"
  if grep -q 'UP' <<<"$state" && grep -q 'bitrate 1000000' <<<"$state" \
     && grep -q 'restart-ms 0' <<<"$state" && [[ "$qlen" == "10" ]]; then
    echo "$CAN 已按官方参数启用：UP / 1 Mbps。"
    exit 0
  fi
  sudo ip link set "$CAN" down
  sudo ip link set "$CAN" type can bitrate 1000000 restart-ms 0
  sudo ip link set "$CAN" txqueuelen 10
  sudo ip link set "$CAN" up
  echo "$CAN 已激活：UP / 1 Mbps / qlen 10。"
else
  # 接口不存在：走官方激活脚本（含 gs_usb 模块加载/USB 绑定）
  sudo bash "$WS/src/agx_arm_ros/scripts/can_activate.sh" "$CAN" 1000000
fi
ip -details link show "$CAN" | head -3
