# 新电脑部署指南

目标：把整个 `grasp2_ws` 复制到另一台 Ubuntu 24.04 + ROS 2 Jazzy 电脑，执行一个脚本
即可完成依赖、CUDA 算子编译、ROS 编译，随后能先跑安全模式再上真机。

## 1. 拷贝哪些文件

**把源码和资产一起拷贝，但排除编译产物：**

```bash
rsync -a --exclude build --exclude install --exclude log --exclude Log \
  --exclude .git --exclude '__pycache__' --exclude 'calib/*.bak_*' \
  ~/grasp2_ws/ user@new-pc:~/grasp2_ws/
```

必须包含的资产（已在仓库目录中）：

| 路径 | 大小约 | 说明 |
|---|---:|---|
| `models/best.pt` | 6 MB | YOLO-seg 模型 |
| `weights/checkpoint-rs.tar` | 12 MB | GraspNet 权重（epoch 18） |
| `calib/hand_eye.yaml` | 4 KB | 眼在手上标定（与相机安装相关） |
| `third_party/pyAgxArm/` | 2 MB | Piper SDK 源码（含本机平台无关 Python 代码） |
| `third_party/graspnet-baseline/` | 3 MB | 已打 PyTorch 2.x 补丁 |
| `third_party/graspnetAPI/` | 6 MB | 抓取表示/可视化库 |
| `src/OrbbecSDK_ROS2/` | 38 MB | Orbbec 相机驱动 + SDK 预编译库 |
| `src/agx_arm_ros/src/` | 28 MB | Piper 驱动、消息和精简后的 piper+gripper URDF |
| `test_data/live_capture.npz` | 1.5 MB | 离线视觉自检样例 |
| `LICENSE` / `THIRD_PARTY.md` | < 20 KB | 自研代码许可证与第三方组件说明 |

**不要拷贝** `build/`、`install/`、`log/`：它们含机器相关绝对路径、CUDA 扩展、
编译产物，换机器后必然出错。`third_party/` 有 `COLCON_IGNORE`，也不参与 colcon。

## 2. 系统前提

- Ubuntu 24.04 x86_64（ARM 亦可，但需重新编译全部包与 CUDA 算子）
- ROS 2 Jazzy：`ros-jazzy-desktop` 或 `ros-jazzy-ros-base + ros-jazzy-rviz2`
- MoveIt 2：`ros-jazzy-moveit`（`setup_deps.sh` 已包含；至少需 `moveit_ros_move_group`、`moveit_configs_utils`、`moveit_msgs`）
- NVIDIA 驱动可用：`nvidia-smi`
- Python 3.12（ROS 2 Jazzy 默认）
- 至少 10GB 空闲磁盘（PyTorch/CUDA 依赖占大头）

确认：

```bash
lsb_release -a
python3 --version
ls /opt/ros
nvidia-smi
```

## 3. 一键安装依赖与编译

```bash
cd ~/grasp2_ws
bash scripts/setup_deps.sh
```

脚本（幂等，可重复执行）执行：

1. `apt` 安装 `can-utils`、`ethtool`、Orbbec 驱动依赖（gflags/glog/nlohmann-json/dw）、
   `ros-jazzy-*` 的 image_transport/rviz/xacro/RSP/camera_info_manager/diagnostic_updater
   以及 `ros-jazzy-moveit` 等；
2. 安装 `uv`（若没有）；
3. 若系统无 `torch`，默认从 `https://download.pytorch.org/whl/cu130` 安装 torch/torchvision；
   其它显卡或驱动可用环境变量覆盖：
   ```bash
   TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 bash scripts/setup_deps.sh
   ```
4. 安装 `ultralytics opencv-python pyyaml scipy numpy python-can`、GraspNet 的
   `transforms3d/open3d/...` 等 Python 依赖到用户 site-packages；
5. 执行 `scripts/patch_graspnet_for_torch2.py`；
6. 若 `pointnet2._ext` / `knn_pytorch` 不可 import，执行
   `scripts/build_graspnet_ops.sh`，按当前 GPU compute capability 自动编译；
7. 安装 Orbbec USB udev 规则（安装后需重插相机）；
8. `source /opt/ros/jazzy/setup.bash && colcon build --symlink-install`。

### 3.1 关于 pyAgxArm

`agx_arm_ros` 的驱动会 `import pyAgxArm`。本项目已把 SDK 源码放入
`third_party/pyAgxArm`，并在 `setup.bash` 中把该目录加入 `PYTHONPATH`，**无需**
全局 pip 安装，也不依赖 GitHub 连接。

### 3.2 换 GPU 或换架构时

`pointnet2` 和 `knn_pytorch` 是 CUDA 编译扩展，与 PyTorch CUDA 主版本和 GPU 架构绑定。
若把工作空间直接拷到另一台 GPU 机器：

```bash
# 清理系统用户 site 里旧的扩展（或直接重跑 build 脚本）
rm -rf ~/.local/lib/python3.12/site-packages/pointnet2*
rm -rf ~/.local/lib/python3.12/site-packages/knn_pytorch*
bash ~/grasp2_ws/scripts/build_graspnet_ops.sh
```

`build_graspnet_ops.sh` 会读取 `torch.version.cuda` 和
`torch.cuda.get_device_capability(0)`，自动安装对应 `nvidia-cuda-*` pip 组件并设置
`TORCH_CUDA_ARCH_LIST`。

### 3.3 只重新编译 ROS 包

修改 Python 源码后如果使用 `--symlink-install`，通常无需重新 build；修改 `setup.py`、
launch、config、C++ 驱动后：

```bash
cd ~/grasp2_ws
source setup.bash
colcon build --symlink-install --packages-select grasp2_demo
```

## 4. 相机配置

使用工作空间中的 `OrbbecSDK_ROS2` 官方驱动（DC1 参数已写入 launch）：

- `camera_name=grasp2_camera` → 话题 `/grasp2_camera/...`；
- `depth_registration=true` → 深度对齐到彩色；
- 彩色 640x480@30，原生深度 640x400@30（DC1 深度档位不含 640x480）；
- `enable_colored_point_cloud=true`，`publish_tf=false`（TF 由视觉节点发布）。

udev 规则在 `src/OrbbecSDK_ROS2/scripts/99-obsensor-libusb.rules`。安装后重插 USB：

```bash
sudo cp ~/grasp2_ws/src/OrbbecSDK_ROS2/scripts/99-obsensor-libusb.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger
```

同一时刻只允许一个进程占用相机（Orbbec Viewer、旧 `grasp_ws` 的相机驱动都要停止）。

## 5. CAN 与机械臂配置

```bash
bash ~/grasp2_ws/scripts/can_up.sh can0
ip -details link show can0 | head -5
```

要求：`UP`，`bitrate 1000000`，`restart-ms 0`，`tx_queue_len 10`。每次开机或重插
USB-CAN 后执行一次。

确认没有其它工作空间驱动占用 CAN：

```bash
pgrep -af 'agx_arm_ctrl_single|gripper_node'
```

新电脑或新臂上电后，先做夹爪零点：

```bash
python3 ~/grasp2_ws/scripts/gripper_zero.py --can can0
python3 ~/grasp2_ws/scripts/gripper_zero.py --check --can can0
```

## 6. 手眼标定

`calib/hand_eye.yaml` 是本机 2026-12-21 charuco 标定结果，格式：

```yaml
T_flange_cam:
  - [r00, r01, r02, tx]
  - [r10, r11, r12, ty]
  - [r20, r21, r22, tz]
  - [0,   0,   0,   1]
```

即 `T_flange_cam`：相机彩色光学系在法兰系下的位姿（眼在手上，X 右/Y 下/Z 前）。

**必须重标的情况：**

- 相机支架/镜头/安装位置改变；
- 更换相机或法兰结构；
- 机械臂重新标零/紧固后光轴变化；
- 现场抓取位置整体固定在某个方向有厘米级偏差。

标定工具参考 `~/ros2_ws/src/piper_hand_eye` 或 `~/test_ws/piper_handeye_ws`。
标定完成后把新的 `T_flange_cam` 放入 `calib/hand_eye.yaml`，运行
`python3 scripts/selftest.py` 做矩阵合法性检查。

## 7. 部署验收流程

```bash
cd ~/grasp2_ws
source setup.bash

# 1) 只读静态检查
python3 scripts/preflight.py

# 2) 离线自检（不动作）
python3 scripts/selftest.py
python3 scripts/selftest.py --vision

# 3) 安全模式启动（驱动不使能，arm_node dry_run）
ros2 launch grasp2_demo demo.launch.py

# 另开终端：
source ~/grasp2_ws/setup.bash
ros2 topic echo --once /grasp2/vision_status
ros2 topic echo --once /grasp2/tcp_pose
bash scripts/grasp.sh    # 只打印离线规划，不动臂

# 4) 真实 MoveIt 规划验收（不使能、不执行；含场景/位姿 IK/避障）
ros2 launch grasp2_demo demo.launch.py plan_only:=true
# 另开终端触发，状态最终为 DONE，全程无机械臂运动
bash scripts/grasp.sh
```

安全模式与 `plan_only` 验收通过、夹爪回零正常、现场清场后：

```bash
ros2 launch grasp2_demo demo.launch.py allow_motion:=true speed_percent:=10
# 等 /grasp2/vision_status = OK 或 OK_TOPDOWN，再手动 trigger
```

## 8. 多工作空间并存建议

本项目默认使用 `/grasp2` 与 `/grasp2_camera` 话题命名空间（含 MoveIt 的
`/grasp2/move_action` 等 action/service），话题层不会和旧 `grasp_ws` 冲突。
TF 为兼容 MoveIt 使用 URDF 原生 `world → base_link` 及 `grasp2_camera_color_optical_frame`；
若与旧工作空间同时启动，可能出现同名 TF 帧，因此仍建议一次只运行一套驱动。
同一台电脑上：

- **USB 相机只有一个**，不能同时打开两个驱动；
- **CAN 也有物理独占控制权**，不能同时让两套 Piper 驱动使能并发命令。

所以真实运行前应只保留一套驱动。也可以给不同项目设置不同 `ROS_DOMAIN_ID` 做图隔离，
但 CAN/USB 仍要物理独占。

## 9. 目录路径策略

所有代码不写死 `/home/mind`：

- `setup.bash` 导出 `GRASP2_WS` 为自身所在目录；
- `paths.py` 会向上寻找同时含 `models/` 和 `weights/` 的目录；
- `setup.bash` 把 `third_party/pyAgxArm` 加入 `PYTHONPATH`；
- 模型/权重/标定默认路径为 `WS / models/best.pt` 等。

因此只要按“复制源码 + 资产”的方式迁移并重新 build，路径无需手动修改。
