#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""部署/运行前只读检查（不发 CAN 命令，不移动机械臂）。

用法（先 source setup.bash）:
    python3 scripts/preflight.py

检查：
  1. 工作空间关键模型/权重/标定/源码是否存在；
  2. Python 与 ROS 运行时依赖能否 import；
  3. Orbbec USB 设备与 SocketCAN 接口是否存在；
  4. 是否还有其它工作空间的 Piper 驱动/夹爪进程（防止 CAN 多主）。
返回码：0=无致命问题，1=有缺失/错误。
"""
import importlib
import subprocess
import sys
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
errors = []
warnings = []


def info(msg):
    """打印 OK 检查项。"""
    print(f'[ OK ] {msg}')


def warn(msg):
    """记录并打印警告项。"""
    warnings.append(msg)
    print(f'[WARN] {msg}')


def fail(msg):
    """记录并打印致命错误项。"""
    errors.append(msg)
    print(f'[FAIL] {msg}')


def run(cmd):
    """安全执行外部命令，捕获异常并返回 CompletedProcess。"""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=3.0)
    except Exception as e:
        return subprocess.CompletedProcess(cmd, 1, '', str(e))


# 1) 关键文件
required = {
    'YOLO 模型': WS / 'models' / 'best.pt',
    'GraspNet 权重': WS / 'weights' / 'checkpoint-rs.tar',
    '手眼标定': WS / 'calib' / 'hand_eye.yaml',
    'Piper SDK': WS / 'third_party' / 'pyAgxArm' / 'pyAgxArm' / '__init__.py',
    'GraspNet 网络': WS / 'third_party' / 'graspnet-baseline' / 'models' / 'graspnet.py',
    'GraspNet API': WS / 'third_party' / 'graspnetAPI' / 'graspnetAPI' / '__init__.py',
}
for label, path in required.items():
    if path.is_file():
        info(f'{label}: {path}')
    else:
        fail(f'{label} 缺失: {path}')

# 2) Python / ROS 模块
sys.path.insert(0, str(WS / 'third_party' / 'pyAgxArm'))
sys.path.insert(0, str(WS / 'third_party' / 'graspnetAPI'))
mods = ['numpy', 'scipy', 'yaml', 'cv2', 'torch', 'ultralytics', 'can',
        'pyAgxArm', 'orbbec_camera_msgs.msg', 'geometry_msgs.msg',
        'visualization_msgs.msg', 'message_filters',
        'moveit_msgs.msg', 'moveit_msgs.action', 'moveit_msgs.srv',
        'control_msgs.action', 'shape_msgs.msg']
for name in mods:
    try:
        importlib.import_module(name)
        info(f'import {name}')
    except Exception as e:
        fail(f'import {name} 失败: {e}')

# MoveIt 运行时包
try:
    from ament_index_python.packages import get_package_share_directory
    for pkg in ('agx_arm_moveit', 'moveit_ros_move_group', 'moveit_configs_utils'):
        get_package_share_directory(pkg)
        info(f'ROS 包: {pkg}')
except Exception as e:
    fail(f'MoveIt ROS 包缺失: {e}')

# graspnet 推理核心还需 CUDA 算子；只检测是否存在，不要求此刻在线编译
for name in ('pointnet2._ext', 'knn_pytorch', 'grasp_nms'):
    try:
        importlib.import_module(name)
        info(f'import {name}')
    except Exception as e:
        warn(f'{name} 尚未可用（若尚未运行 scripts/build_graspnet_ops.sh 属正常）: {e}')

# 3) USB 摄像机与 CAN
lsusb = run(['lsusb'])
usb_text = lsusb.stdout.lower()
if 'orbbec' in usb_text or '2bc5:' in usb_text:
    info('检测到 Orbbec USB 设备')
else:
    warn('lsusb 未看到 Orbbec 设备（检查电源/USB/是否被占用）')

ip = run(['ip', '-br', 'link', 'show', 'type', 'can'])
can_text = ip.stdout
if can_text.strip():
    info('CAN 接口:\n' + can_text.rstrip())
else:
    warn('未看到 SocketCAN 接口；请插好 USB-CAN 并运行 scripts/can_up.sh can0')

# 4) 其它工作空间的驱动/夹爪进程（只读进程表，不发信号）
own = str(WS)
others = []
for pattern in ('agx_arm_ctrl_single', 'gripper_node'):
    r = run(['pgrep', '-af', pattern])
    for line in r.stdout.splitlines():
        if 'pgrep' in line or own in line:
            continue
        others.append(line.strip())
if others:
    warn('发现其它工作空间的 Piper 驱动/夹爪进程，真机运动前请先停止:\n  ' +
         '\n  '.join(others[:6]))
else:
    info('没有发现其它工作空间的 Piper 驱动/夹爪进程')

# 5) 当前 ROS 图里是否已有 agx 驱动（可选提示）
r = run(['ros2', 'node', 'list'])
if r.returncode == 0:
    nodes = [n for n in r.stdout.splitlines() if 'agx_arm' in n or 'camera' in n]
    if nodes:
        info('当前 ROS 图节点: ' + ', '.join(nodes[:10]))
else:
    warn('ros2 node list 不可用（确认已 source setup.bash）')

print('\n===== preflight 汇总 =====')
print(f'errors={len(errors)} warnings={len(warnings)}')
if errors:
    print('请先修复 FAIL 项。')
    sys.exit(1)
print('关键项通过；真机前请再完成人工安全检查（清场、急停、夹爪回零）。')
