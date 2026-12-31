#!/usr/bin/env bash
# =============================================================================
# grasp2_ws 新电脑一键部署（Ubuntu 24.04 + ROS2 Jazzy）
# -----------------------------------------------------------------------------
# 前提：
#   1. 已安装 ROS2 Jazzy（desktop 或 ros-base + rviz2）；
#   2. NVIDIA 驱动和 nvidia-smi 可用（GraspNet 推荐 GPU，无 GPU 也可纯 CPU 慢跑）；
#   3. 整个 grasp2_ws 已复制到新电脑（包含 third_party/models/weights/calib）。
#
# 本脚本做五件事（幂等，可重复运行）：
#   1. apt 安装编译 Orbbec 相机与 ROS/RViz 所需依赖；
#   2. 用户级安装 PyTorch/Ultralytics/OpenCV/SciPy/python-can 等 Python 依赖；
#      * 若已有 torch 则不动；没有时默认安装 cu130，可用 TORCH_INDEX_URL 覆盖；
#   3. 给 third_party/graspnet-baseline 打 PyTorch 2.x 补丁；
#   4. 按本机 GPU 架构编译 pointnet2/knn 两个 CUDA 算子；
#   5. 安装 Orbbec udev 规则并 colcon 编译工作空间。
#
# 关于 Piper SDK：
#   pyAgxArm 源码已经放在 third_party/pyAgxArm，setup.bash 会自动加入
#   PYTHONPATH，不需要执行 pip install pyAgxArm，也不依赖 GitHub 连通。
#
# 用法:
#   bash scripts/setup_deps.sh
#   TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 bash scripts/setup_deps.sh
# =============================================================================
set -euo pipefail

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=/usr/bin/python3
ROS_DISTRO="${ROS_DISTRO:-jazzy}"
PYVER="$($PY -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
USER_SITE="$HOME/.local/lib/python$PYVER/site-packages"
export PATH="$HOME/.local/bin:$PATH"
export WS

echo "=== [1/6] apt 依赖 ==="
sudo apt-get update
sudo apt-get install -y \
  can-utils ethtool libusb-1.0-0-dev libudev-dev \
  libgflags-dev nlohmann-json3-dev libgoogle-glog-dev libdw-dev \
  "ros-${ROS_DISTRO}-xacro" \
  "ros-${ROS_DISTRO}-rviz2" \
  "ros-${ROS_DISTRO}-robot-state-publisher" \
  "ros-${ROS_DISTRO}-moveit" \
  "ros-${ROS_DISTRO}-tf2-ros" \
  "ros-${ROS_DISTRO}-message-filters" \
  "ros-${ROS_DISTRO}-cv-bridge" \
  "ros-${ROS_DISTRO}-rclcpp-components" \
  "ros-${ROS_DISTRO}-image-transport" \
  "ros-${ROS_DISTRO}-image-transport-plugins" \
  "ros-${ROS_DISTRO}-compressed-image-transport" \
  "ros-${ROS_DISTRO}-image-publisher" \
  "ros-${ROS_DISTRO}-camera-info-manager" \
  "ros-${ROS_DISTRO}-diagnostic-updater" \
  "ros-${ROS_DISTRO}-backward-ros"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "=== [2/6] Python 依赖 ==="
# PyTorch 最大且与显卡/驱动相关：已有所需 torch 时不覆盖。
if ! $PY -c 'import torch' >/dev/null 2>&1; then
  TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"
  echo "未检测到 torch，从 $TORCH_INDEX_URL 安装；其他 GPU 可设置 TORCH_INDEX_URL 覆盖"
  uv pip install --python "$PY" --target "$USER_SITE" \
    torch torchvision --index-url "$TORCH_INDEX_URL"
else
  $PY -c 'import torch; print("torch", torch.__version__, "CUDA", torch.version.cuda)'
fi

uv pip install --python "$PY" --target "$USER_SITE" \
  ultralytics opencv-python pyyaml scipy numpy tqdm Pillow \
  transforms3d open3d trimesh pywavefront scikit-image matplotlib \
  autolab_core autolab-perception python-can

echo "=== [3/6] GraspNet PyTorch 2.x 补丁 ==="
$PY "$WS/scripts/patch_graspnet_for_torch2.py"

echo "=== [4/6] GraspNet CUDA 算子 ==="
# 导入顺序必须是 torch 在前，pointnet2._ext 在后（libc10.so 依赖）。
if ! $PY - <<'PY' >/dev/null 2>&1
import sys, os, torch
base = os.path.join(os.environ['WS'], 'third_party', 'graspnet-baseline')
sys.path.insert(0, os.path.join(base, 'pointnet2'))
import pointnet2._ext
from knn_pytorch import knn_pytorch
PY
then
  bash "$WS/scripts/build_graspnet_ops.sh"
else
  echo "pointnet2._ext / knn_pytorch 已可导入，跳过重复编译。"
fi

echo "=== [5/6] Orbbec USB udev 规则 ==="
RULE="$WS/src/OrbbecSDK_ROS2/scripts/99-obsensor-libusb.rules"
if [[ -f "$RULE" ]]; then
  sudo cp "$RULE" /etc/udev/rules.d/99-obsensor-libusb.rules
  sudo udevadm control --reload-rules
  sudo udevadm trigger
else
  echo "[警告] 找不到 $RULE" >&2
fi

echo "=== [6/6] colcon 编译 ==="
cd "$WS"
# 设置 +u 兼容 ROS setup 脚本；--symlink-install 便于现场直接改 Python 参数/代码。
set +u
source "/opt/ros/${ROS_DISTRO}/setup.bash"
set -u
colcon build --symlink-install

echo ""
echo "=== 部署完成 ==="
echo "1) 重新插拔相机 USB（使 udev 生效）"
echo "2) 每个终端先: source $WS/setup.bash"
echo "3) 激活 CAN: bash $WS/scripts/can_up.sh can0"
echo "4) 停止其他工作空间的旧驱动，避免多套 Piper 驱动同时占据 CAN"
echo "5) 安全模式: ros2 launch grasp2_demo demo.launch.py"
echo "6) 允许运动: ros2 launch grasp2_demo demo.launch.py allow_motion:=true"
