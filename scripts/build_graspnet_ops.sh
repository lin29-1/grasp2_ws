#!/usr/bin/env bash
# =============================================================================
# GraspNet CUDA 算子编译脚本（系统 python3 + 用户 site-packages，无需 root）
# -----------------------------------------------------------------------------
# 编译 graspnet-baseline 依赖的两个 PyTorch C++/CUDA 扩展并装入用户 site：
#   1) pointnet2._ext  PointNet++ 球/柱查询、分组、插值、最远点采样（推理必需）
#   2) knn_pytorch     KNN 算子（碰撞检测用）
# 同时以 --no-deps 安装 graspnetAPI（其声明的 grasp_nms 等依赖不需要，
# 用 numpy 垫片替代，见 setup_deps.sh 第 5 步）。
#
# 环境要点：
#   - nvcc 来自 pip 包 nvidia-cuda-nvcc/crt/nvvm/cccl（版本自动对齐 torch 的
#     CUDA 主版本；错位会报 "Unsupported .version 9.x"）
#   - CUDA_HOME = 用户 site/nvidia/cuXX（pip 版 CUDA 布局；脚本自动补
#     lib64 / libcudart.so 符号链接）
#   - TORCH_CUDA_ARCH_LIST 自动按本机 GPU 计算能力生成（换 GPU 无需改脚本）
#
# 用法: bash scripts/build_graspnet_ops.sh
# =============================================================================
set -euo pipefail

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WS
PY=/usr/bin/python3                      # ROS2 节点使用的解释器
PYVER="$($PY -c 'import sys;print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
USER_SITE="$HOME/.local/lib/python$PYVER/site-packages"
export PATH="$HOME/.local/bin:$PATH"     # uv

# ---- 0. 读取 torch 的 CUDA 版本与 GPU 架构 ----------------------------------
CUDA_VER="$($PY -c 'import torch;print(torch.version.cuda.split(".")[0])')"   # 如 13
ARCH="$($PY -c 'import torch;print(".".join(map(str,torch.cuda.get_device_capability(0))))')"  # 如 12.0
CU="$USER_SITE/nvidia/cu$CUDA_VER"
echo "torch CUDA=$CUDA_VER  GPU arch=$ARCH  CU_HOME=$CU"

# ---- 1. CUDA 编译组件齐全且版本一致 -----------------------------------------
uv pip install --python "$PY" --target "$USER_SITE" \
  "nvidia-cuda-nvcc==$CUDA_VER.*" "nvidia-cuda-crt==$CUDA_VER.*" \
  "nvidia-nvvm==$CUDA_VER.*" "nvidia-cuda-runtime==$CUDA_VER.*" \
  "nvidia-cuda-cccl==$CUDA_VER.*"

# ---- 2. 伪装标准 CUDA_HOME ---------------------------------------------------
export CUDA_HOME="$CU"
export PATH="$CUDA_HOME/bin:$PATH"
[ -e "$CU/lib64" ] || ln -s lib "$CU/lib64"
[ -e "$CU/lib/libcudart.so" ] || ln -s "libcudart.so.$CUDA_VER" "$CU/lib/libcudart.so"

# ---- 3. 架构与并行度 ----------------------------------------------------------
export TORCH_CUDA_ARCH_LIST="$ARCH"
export MAX_JOBS="$(nproc)"

echo "nvcc: $(nvcc --version | tail -1)"

# ---- 4. 编译安装扩展（--no-deps/--no-build-isolation：复用已装 torch）---------
cd "$WS/third_party/graspnet-baseline"
uv pip install --python "$PY" --target "$USER_SITE" --no-deps --no-build-isolation \
  ./pointnet2 ./knn
uv pip install --python "$PY" --target "$USER_SITE" --no-deps --no-build-isolation \
  "$WS/third_party/graspnetAPI"

# ---- 5. 冒烟测试 --------------------------------------------------------------
"$PY" - << 'PYEOF'
import os, sys, torch
BASE = os.path.join(os.environ['WS'], 'third_party', 'graspnet-baseline')
sys.path.insert(0, os.path.join(BASE, 'pointnet2'))
import pointnet2._ext as _ext
from knn_pytorch import knn_pytorch
print('[OK] pointnet2._ext 与 knn_pytorch 导入成功')
import pointnet2_utils
xyz = torch.rand(1, 1024, 3, device='cuda')
idx = pointnet2_utils.furthest_point_sample(xyz, 128)
assert idx.shape == (1, 128)
print('[OK] furthest_point_sample kernel:', tuple(idx.shape))
ref = torch.rand(1, 3, 256, device='cuda'); qry = torch.rand(1, 3, 64, device='cuda')
inds = torch.empty(1, 4, 64, dtype=torch.long, device='cuda')
knn_pytorch.knn(ref, qry, inds)
print('[OK] knn kernel:', tuple(inds.shape))
PYEOF
echo "=== GraspNet 算子编译完成 ==="
