# grasp2_ws — YOLO 分割 + GraspNet + Piper 最小抓取 Demo（ROS 2 Jazzy）

> GitHub 仓库：<https://github.com/lin29-1/grasp2_ws>

本项目是一个**尽量简单、可拷贝部署、带 RViz** 的端到端视觉抓取示例：

```text
Orbbec Dabai DC1 彩色+对齐深度
        │
        ▼
YOLO-seg 实例分割
        │  每个实例掩码内点云
        ▼
GraspNet 6-DoF 抓取估计（支持倾斜/侧抓）
        │  手眼变换：T_base_flange @ T_flange_cam @ T_cam_grasp
        ▼
/ grasp2 / tcp_pose   ← 抓取中心 TCP 位姿（base_link 系）
        │
        ▼
arm_node：MoveIt 2 位姿目标 IK + 路径规划（OMPL / 碰撞场景）
        │  MoveGroup → FollowJointTrajectory → moveit_bridge
        │  /grasp2/control/move_j（50Hz Hermite 关节流）
        ▼
Piper agx_arm_ctrl 驱动 → 抓取 → 抬起 → 移动到放置位姿 → 返回
        │
        └── RViz：机械臂/夹爪模型、彩色点云、3D 抓取框、目标坐标轴、分割/叠加图
```

- 相机：Orbbec **Dabai DC1**（工作空间内置官方 `orbbec_camera` 驱动）
- 机械臂：AgileX **Piper** + AGX 夹爪（内置官方 `agx_arm_ctrl` 驱动和 `pyAgxArm` SDK 源码）
- 识别：YOLO 分割模型 `models/best.pt`（当前类别：`test_tube`, `red_block`）
- 抓取估计：GraspNet-1Billion（`weights/checkpoint-rs.tar`，已适配 PyTorch 2.x）
- 路径规划：默认使用 **纯 MoveIt 2 直达模式**（位姿约束 IK + OMPL RRTConnect + 高精度桌面碰撞盒）；不再分段做 hover/pre-grasp。`use_moveit:=false` 仅保留作旧模式调试回退。
- 坐标系：话题/动作/服务在独立命名空间 **`/grasp2`**；TF 使用 URDF 原生 `world → base_link`（MoveIt 规划帧为 `world`，与 `base_link` 恒等）。

> 首次使用前请先阅读 [`docs/SAFETY.md`](docs/SAFETY.md)。

## 验证记录

### 2026-12-31 YOLO 模式瓶盖抓取

- 现状 `models/best.pt` 的 `test_tube` 标签 = 黑色瓶盖；YOLO 几何模式（`use_graspnet:=false`）下，
  黑盖深度约 4% 有效像素且只落在盖子一侧边缘，导致点云 OBB 中心比 2D 掩码质心偏前约 11mm（+4mm y），
  表现为“抓瓶盖位置太前”；
- 改为瓶盖类用 2D 掩码质心反投影定中心后，实测同一帧 TCP 由 `(+0.298,+0.002,+0.023)`
  回到 `(+0.286,-0.002,+0.023)`（`base_link`，m）；
- `selftest.py` 新增瓶盖中心/偏移检查。

### 2026-12-24 当前版本（未使能真机）

- MoveIt 直达模式 `plan_only`：59.1° 斜抓 8 步全部通过，抓取/抬升/放置均由
  MoveIt KDL IK + OMPL 规划；桌面场景仅保留高精度桌面盒；
- 直达路径离线网格检查：抓取/抬升/放置/返回四段的最低夹爪碰撞网格高度约
  45 / 54 / 21 / 21mm，远高于桌面（规划碰撞盒顶面为 `table_z_m + 3mm`），下降过程
  不会进入桌面以下；
- 模拟执行：张爪实际宽度确认 → `/grasp2/exec_state = DONE`，4 段 MoveIt 轨迹经
  50Hz Hermite 关节流执行，实际最大单拍命令变化约 0.8~0.9°；
- 连续循环节拍优化：自动冷却 5s→1s；张爪目标不低于上一轮释放宽度，减少重复收拢；
  桥接不再重复等待末端收敛，统一由 arm_node 以 `stable_s=0.25` 检查；
- `/grasp2/planned_path` 发布 4 段青色 OMPL 路径；`selftest.py`、`preflight.py` 通过；
- 真机尚未复测，首次运行仍应使用 `allow_motion:=true speed_percent:=10`。

### 2026-12-23 历史实机记录（旧分段流程）

- 目标 `red_block`：YOLO 置信度 0.84~0.95；
- 视觉路径同时验证了 `GraspNet 27.6° 非垂直抓取` 与 `topdown_fallback` 正上方兜底；
- 真机执行 12/12 步全部完成：接近 → 下探 → 夹爪闭合到约 36.5mm → 抬起 → 轻放 → 释放 → 返回；
- `/grasp2/exec_state = DONE`，夹爪张开 86.5mm，RViz 正常；
- 实机释放后的相机画面：`docs/images/after_grasp.png`。

![实机抓取后画面](docs/images/after_grasp.png)

---

## 1. 目录结构

```text
grasp2_ws/
├── README.md                    # 本文档（总入口）
├── LICENSE                      # 自研代码许可证（Apache-2.0）
├── THIRD_PARTY.md               # 随仓库携带的第三方组件与许可证说明
├── .gitignore / .gitattributes  # 构建产物忽略规则与二进制/换行约定
├── setup.bash                   # ★ 每个终端先 source 此文件
├── models/best.pt               # YOLO-seg 模型
├── weights/checkpoint-rs.tar    # GraspNet 权重
├── calib/hand_eye.yaml          # 眼在手上标定 T_flange_cam（本机标定结果）
├── test_data/
│   ├── live_capture.npz         # 离线端到端自检用的一帧 RGB-D+法兰位姿
│   └── rgbd_00.npz              # 早期 RGB-D 后备样例
├── docs/
│   ├── ARCHITECTURE.md          # 数据流、TF、抓取系、IK、执行状态机
│   ├── DEPLOY.md                # 新电脑部署、依赖、校准步骤
│   ├── TROUBLESHOOTING.md       # 相机/夹爪/IK/RViz 常见问题
│   └── SAFETY.md                # 真机安全检查清单
├── scripts/
│   ├── setup_deps.sh            # 新电脑一键装依赖 + 编译 CUDA 算子 + colcon build
│   ├── build_graspnet_ops.sh    # 按本机 GPU 架构编译 pointnet2/knn
│   ├── patch_graspnet_for_torch2.py # PyTorch 2.x 补丁（幂等）
│   ├── can_up.sh                # 激活 can0（1Mbps，每次开机一次）
│   ├── gripper_zero.py          # 夹爪零点标定/开合自检
│   ├── preflight.py             # 只读部署检查（文件/依赖/USB/CAN/重复驱动）
│   ├── selftest.py              # 离线自检（IK/规划/--vision 推理，不动臂）
│   ├── grasp.sh                 # 手动发布一次 /grasp2/trigger
│   └── stop.sh                  # 停止本工作空间的节点
├── src/
│   ├── OrbbecSDK_ROS2/          # 官方 Orbbec 相机驱动（精简为 camera + msgs）
│   ├── agx_arm_ros/src/
│   │   ├── agx_arm_ctrl/        # 官方 Piper 驱动节点（话题控制/反馈）
│   │   ├── agx_arm_msgs/        # 驱动消息
│   │   ├── agx_arm_description/ # 仅保留 piper + agx_gripper 模型
│   │   └── agx_arm_moveit/      # MoveIt 2 URDF/SRDF/OMPL 配置
│   └── grasp2_demo/             # ★ 本项目唯一自研功能包
│       ├── grasp2_demo/
│       │   ├── vision_node.py      # YOLO+GraspNet+手眼→/grasp2/tcp_pose
│       │   ├── arm_node.py         # 目标→MoveIt 位姿 IK+路径规划/执行（默认直达）
│       │   ├── moveit_bridge.py    # FollowJointTrajectory→control/move_j（Hermite 重采样）
│       │   ├── gripper_node.py     # 200Hz 夹爪流式控制（固件死区适配）
│       │   ├── gripper_clearance.py# 夹爪 STL 凸包最低点（防顶桌/防穿桌）
│       │   ├── ik_solver.py        # 解析全分支 IK（视觉预筛/旧模式调试）
│       │   ├── cloud_utils.py      # 深度点云/夹爪可视化（不依赖PyTorch）
│       │   ├── graspnet.py         # GraspNet 推理/碰撞过滤封装（按需导入）
│       │   ├── math_utils.py       # Pose/矩阵/抓取系→TCP/法兰变换
│       │   ├── image_utils.py      # 图像消息转换
│       │   └── paths.py            # 自动定位工作空间根
│       ├── config/grasp2.yaml      # 全部参数（逐行中文注释）
│       ├── launch/demo.launch.py   # 一键启动（MoveIt 栈默认随启）
│       ├── launch/moveit_group.launch.py  # 定制 move_group（无 octomap/看门狗放宽）
│       └── rviz/grasp2.rviz        # RViz 配置
└── third_party/
    ├── pyAgxArm/                 # 内置 Piper Python SDK（setup.bash 加入 PYTHONPATH）
    ├── graspnet-baseline/        # 已打 PyTorch 2.x 补丁
    ├── graspnetAPI/              # 抓取表示库
    └── grasp_nms/                # 纯 numpy NMS 垫片
```

`third_party/` 已放 `COLCON_IGNORE`，不参与 `colcon build`；只由节点在运行时按路径 import。

---

## 2. 快速开始

> 所有需要 `ros2` 的终端都必须先：

```bash
source /path/to/grasp2_ws/setup.bash
```

### 2.1 新电脑部署

前提：Ubuntu 24.04、ROS 2 Jazzy、NVIDIA 驱动可用。

```bash
# 拷贝工作空间时不要带 build/ install/ log/
# 在新电脑上执行：
bash ~/grasp2_ws/scripts/setup_deps.sh
```

脚本会安装 apt/Python 依赖、打 GraspNet 补丁、按本机 GPU 编译 CUDA 算子、安装
Orbbec udev 规则并执行 `colcon build --symlink-install`。PyAgxArm SDK 已内置，
**不需要 pip install pyAgxArm**。详见 [`docs/DEPLOY.md`](docs/DEPLOY.md)。

### 2.2 每次开机/上电

```bash
source ~/grasp2_ws/setup.bash
bash ~/grasp2_ws/scripts/can_up.sh can0
python3 ~/grasp2_ws/scripts/preflight.py

# 夹爪每次断电后执行零点/开合自检；以“实际开合是否跟随”为准
# （部分固件 homing 标志可能为 0，但在官方驱动初始化后仍能动作）
python3 ~/grasp2_ws/scripts/gripper_zero.py --can can0
python3 ~/grasp2_ws/scripts/gripper_zero.py --check --can can0
```

同时确认：

1. 机械臂已上电、周边清场、硬件急停在手边；
2. 没有其它工作空间的 `agx_arm_ctrl_single` / `gripper_node` 在运行（同一 `can0`
   不允许两套驱动同时控制）；
3. 没有其它相机进程占用 Dabai DC1（如 Orbbec Viewer 或旧 `grasp_ws`）。

### 2.3 先跑安全模式（推荐）

默认 `allow_motion=false`：

- 臂驱动启动，但 `auto_enable=false`、`control_enabled=false`，只读反馈；
- `arm_node` 强制 `dry_run=true`，手动 trigger 只打印离线规划日志，**不调用 MoveIt、
  不发 `/control/*` 运动命令**；
- MoveIt 栈（`move_group` + `moveit_bridge` + RSP）仍会启动，方便检查机器人模型；
- 相机、视觉、RViz 正常显示。

如果要在不使能机械臂的前提下做**真实 MoveIt 规划验收**（含碰撞场景/位姿 IK/避障，
但绝不执行），加 `plan_only:=true`：
```bash
ros2 launch grasp2_demo demo.launch.py plan_only:=true
# 另开终端触发；状态最终仍为 DONE，但全程不使能、不执行
bash ~/grasp2_ws/scripts/grasp.sh
```

```bash
ros2 launch grasp2_demo demo.launch.py
```

另开终端（同样 source 后）检查/触发一次 dry-run：

```bash
bash ~/grasp2_ws/scripts/grasp.sh
ros2 topic echo /grasp2/exec_state
```

确认 RViz 中能看到：

- `Piper` 模型随实际关节更新；
- `SceneCloud` 彩色点云（`/grasp2/scene_cloud_base`，已在 base 系）；
- `PlannedPath` MoveIt 规划路径（`/grasp2/planned_path`；默认直达模式为青色 OMPL，旧分段模式的笛卡尔段为橙色）；
- 3D 夹爪矩形、绿色目标箭头（`/grasp2/markers`）；3D 视图只显示短标签 `GN=0.26`（GraspNet 原始分）或 `TOP=0.10`（正上方兜底）；完整 `物体名 / GN / eff / tilt` 在 `/grasp2/debug_image` 的 2D 叠加图和日志中；
- 目标坐标轴（`/grasp2/tcp_pose`）；
- 三个图像面板：相机原图、分割、掩码+夹爪叠加图。

> RViz 的 RobotModel 已正确设置 `Fixed Frame: base_link`，会跟随真实关节反馈。
> TF 坐标轴默认不显示，避免十多个粗大的红绿蓝轴遮住机械臂模型；需要时可手动
> Add → TF。MoveIt 规划帧为 `world`，且 `world → base_link` 是恒等固定关节。

![修复后的 RViz 画面](docs/images/rviz_fixed.png)

### 2.4 真机运动模式

确认安全模式一切正常且夹爪已回零后：

```bash
ros2 launch grasp2_demo demo.launch.py allow_motion:=true speed_percent:=10
```

- `allow_motion=true` 才会使能臂驱动并启动 `gripper_node`；
- 速度建议先用 `10`（百分比）；该值同时映射为 MoveIt 的 velocity/acceleration scale；
- `auto_execute` 默认 `false`：**必须手动触发**，不会一看到物体就动臂；
- 默认 `use_moveit:=true`：MoveIt 规划并执行；若需回退旧 `IK + move_j`，加
  `use_moveit:=false`。

等待视觉状态变为 `OK` 或 `OK_TOPDOWN`（`ros2 topic echo /grasp2/vision_status`），
确认 RViz 中目标位置正确后触发一次：

```bash
bash ~/grasp2_ws/scripts/grasp.sh
```

执行序列（默认纯 MoveIt 直达，抓取/抬升用位姿目标，放置是“悬停 + 竖直下放”）：

```text
同步场景(桌面) → 张爪 → MoveIt 位姿目标直接规划到抓取位姿(IK+OMPL)
→ 力限闭合 → MoveIt 位姿目标抬升 → 关节目标到放置点正上方 place_hover_dist
→ 笛卡尔竖直下放到 place_pose → 释放 → 笛卡尔竖直抬起 → 关节目标返回触发前位姿(OMPL)
```

`moveit_direct_grasp=true`（默认）时，抓取与抬升直接作为位姿约束交给 MoveIt，
由 MoveIt 的 KDL IK 求关节解并用 OMPL 规划整条路径；规划场景只保留桌面盒与
夹爪网格（不注入物体盒，避免目标位姿自身被判碰撞）。抬升若在原姿态下无 IK
（Piper J5 只有 ±70°：竖直抓取后抬不高），自动改试 10~30° 小倾角/更短距离的
位姿备选（只影响中间抬升，不改最终抓取与放置姿态）。放置则固定为
“正上方悬停（悬停姿态自动带最小可行倾角）→ 笛卡尔直线竖直下放 → 释放 → 竖直升起”，
TCP 走一条竖直直线。默认 `place_keep_grasp_orientation=true` 保留抓取倾角，
避免斜抓物体被掰歪；同时 `place_lock_yaw=true` 会绕 base Z 把末端 yaw 锁定为
`place_pose` 的 yaw（正放、不扭腕）。如需完全转回竖直向下放置，把
`place_keep_grasp_orientation` 设为 `false`。

轨迹经 `arm_controller/follow_joint_trajectory` 交给 `moveit_bridge`：按轨迹自带的
位置/速度做三次 Hermite 插值，以 50Hz `control/move_j` 关节流下发；下发线程被调度
拖晚时顺延后续时刻而不跳拍。模式帧只在模式切换或空闲 >0.75s 后发送一次。
`moveit_bridge.smooth_enabled`（零相位 Savitzky-Golay 平滑，窗口 0.12s、偏差上限 1°）
默认关；真机实测 100Hz + 固件 100% 反而更抖，所以默认是 50Hz + 固件速度与
`speed_percent` 相同（`firmware_speed_percent` 留空）。想试平滑可在线开：
`ros2 param set /grasp2/moveit_bridge smooth_enabled true`。

`place_pose` 的 x/y 与姿态默认 `(0.30, 0, …)`、`(180°,0°,180°)`（pitch=0 竖直向下）。
放置 z 默认**跟随抓取时 TCP 高度**（`place_z_follow_grasp: true`，+3mm 轻放余量）：
物体从桌面抓起来时 TCP 高度 = 桌面 + 抓持点高度，所以放回桌面时 TCP 回到同一高度即可，
不用知道试管有多高（`place_pose` 的 z=0.04 只在关闭该选项时使用）。
注意 Piper J5 只有 ±70°：竖直向下可达的最高 TCP z≈0.12m，再高只能带几度倾角。

### 2.4.1 抓瓶盖（`test_tube`，GraspNet）

当前 `models/best.pt` 的 `test_tube` 标签标注的就是瓶盖。只抓瓶盖（忽略 `red_block`）：

```bash
# 安全模式：只显示、规划，不使能机械臂
ros2 launch grasp2_demo demo.launch.py target_classes:=test_tube

# 确认识别、目标位姿与离线 IK 都正确后，再允许运动
ros2 launch grasp2_demo demo.launch.py target_classes:=test_tube \
    allow_motion:=true speed_percent:=10
```

> **模型要求**：当前 `models/best.pt` 包含 `test_tube`（瓶盖）和 `red_block`。
> 换了别的权重/类名时，用 `target_classes:=<类名>` 覆盖（同时把类名写进
> `cap_classes` 才能启用瓶盖专用中心/偏移补偿）。

瓶盖抓取的关键配置（`config/grasp2.yaml`，来自 2026-12-31 联调）：

| 参数 | 值 | 作用 |
|---|---:|---|
| `conf_min` | 0.06 | 白盖 YOLO 置信度只有 0.1~0.6，0.45 会漏检 |
| `mask_dilate_px` | 5 | 小掩码不外扩太多，避免把桌面点卷进点云 |
| `max_tilt_deg` | 115 | 放宽倾角，允许 GraspNet 的斜/侧候选参与筛选 |
| `approach_check_dist` | 0.02 | 预接近点 IK 预筛距离（0.08 时 0° 竖直候选过不了） |
| `ws_box` | `[0.05,0.65,-0.20,0.10,0,0.65]` | 把画面边缘的误检挡在工作空间外 |
| `grasp_offset_base` | `[0.012,0,0.02]` | GraspNet 斜抓（25.6°）时把抓取点往前挪 1.2cm，对准盖子 |
| `enable_topdown_fallback` | `false` | 只用 GraspNet 抓；候选被筛光就 `NO_GRASP`，不退到正上方兜底 |
| `place_keep_grasp_orientation`（arm_node） | `true` | 放置时保留抓取倾角（斜抓不掰回竖直，免得放倒） |
| `place_lock_yaw`（arm_node） | `true` | 保留抓取倾角的前提下，把末端 yaw 固定为 `place_pose` 的 yaw（正放） |

如果抓取点偏前/偏后，可在线微调 `grasp_offset_base`（base 系，单位米）：

```bash
ros2 param set /grasp2/vision_node grasp_offset_base "[0.012, 0.0, 0.02]"
```

确认准了再写回 `config/grasp2.yaml` 并 `colcon build`。

#### 瓶盖抓取中心偏前/偏后（YOLO 几何模式）

YOLO 几何模式下，`cap_classes`（默认 `test_tube`）里的类别会走瓶盖专用中心估计：

1. **中心用 2D 分割掩码质心反投影**（掩码内有效深度中位数）：黑盖深度很稀疏时
   点云常只落在盖子的某一侧边缘，会把中心往前/往外拉偏十几毫米；掩码轮廓完整，
   质心更稳；
2. 方向/宽度仍从实例顶部 `cap_top_face_ratio`（默认 15%）高度带的点云估；
3. 最后再叠加 `cap_grasp_offset_base`（base 系，默认 `[0,0,0]`）做微调：
   **抓瓶盖时位置还太前 → 把 x 调负（如 `-0.005`）；太后 → 调正**，y 同理。

可在线微调（不用重启）：

```bash
ros2 param set /grasp2/vision_node cap_grasp_offset_base "[-0.005, 0.0, 0.0]"
ros2 param set /grasp2/vision_node cap_top_face_ratio 0.15
```

确认准了再写回 `config/grasp2.yaml` 并 `colcon build`。

### 2.4.2 连续抓取（一直抓）

连续抓取使用执行节点自带的 `auto_execute`，不需要手工反复发 `/grasp2/trigger`：

```bash
ros2 launch grasp2_demo demo.launch.py \
    allow_motion:=true auto_execute:=true speed_percent:=10
ros2 param set /grasp2/arm_node auto_execute false    
```

抓瓶盖时加 `target_classes:=test_tube`：

```bash
ros2 launch grasp2_demo demo.launch.py \
    target_classes:=test_tube \
    allow_motion:=true auto_execute:=true speed_percent:=10
```

运行逻辑：

1. `vision_node` 发布新的 `/grasp2/tcp_pose` 和 `/grasp2/grasp_info`；
2. `arm_node` 收到目标后自动开始一轮抓取，不需要 `scripts/grasp.sh`；
3. 一轮结束后状态变为 `DONE`，等待 `auto_cooldown_s`（默认 1 秒）；
4. 冷却结束且视觉再次发布有效目标时，自动开始下一轮。

调整冷却时间（单位秒）：

```bash
# 仅当前进程临时生效
ros2 param set /grasp2/arm_node auto_cooldown_s 1.0

# 永久生效：修改 config/grasp2.yaml 后重新 colcon build
# auto_cooldown_s: 1.0
```

观察是否在循环：

```bash
ros2 topic echo /grasp2/exec_state
# 应反复出现 RUNNING -> DONE -> RUNNING -> DONE
```

停止连续抓取：

```bash
# 只关闭后续自动触发；当前正在执行的一轮会先完成
ros2 param set /grasp2/arm_node auto_execute false

# 立即停止本工作空间节点；真机紧急情况优先按实体急停
bash ~/grasp2_ws/scripts/stop.sh
```

如果 `auto_execute:=true` 后机械臂重复抓同一个物体，是因为释放后的物体仍在相机视野和目标类型内。
把 `place_pose` 移到视觉检测区域外，或在抓取位放一个新物体/传送带供下一轮识别即可。

如果确实想手动循环发触发，也可以运行下面的脚本，但这只是备用方式，优先用 `auto_execute:=true`：

```bash
while true; do
  ros2 topic pub --once /grasp2/trigger std_msgs/msg/Empty '{}'
  sleep 8
done
```

`arm_node` 在执行中会忽略重复触发；手动循环的间隔必须大于一轮动作时间和视觉重新检测周期。

### 2.4.3 关闭 GraspNet（纯 YOLO 几何抓取）

如果只想用 YOLO 分割 + 深度点云直接抓取，可以关闭 GraspNet：

```bash
ros2 launch grasp2_demo demo.launch.py \
    allow_motion:=true use_graspnet:=false speed_percent:=10
```

抓瓶盖时再加 `target_classes:=test_tube`：

```bash
ros2 launch grasp2_demo demo.launch.py \
    use_graspnet:=false target_classes:=test_tube \
    allow_motion:=true speed_percent:=10
```

关闭后的流程：

1. YOLO-seg 输出实例掩码；
2. 把对齐深度图按掩码变成相机系点云，再变换到 `base_link`；
3. 取实例顶部点云估计中心，做水平 PCA 得到短轴/长轴
   （瓶盖类改用 2D 掩码质心反投影定中心 + 顶部 `cap_top_face_ratio` 高度带定方向，
   并可用 `cap_grasp_offset_base` 微调）；
4. 枚举正上方 TCP 的两个开合方向，按点云跨度估计夹爪宽度；
5. 继续执行工作空间、指尖离桌和夹爪控制检查；抓取位姿 IK 与路径均由 MoveIt 完成。

这种模式下：

- `use_graspnet:=false` 时**不会加载 GraspNet 权重，也不会导入 GraspNet 推理封装和 CUDA 点云算子**；YOLO 推理本身仍使用 PyTorch；
- 固定采用正上方抓取，不做非垂直 6-DoF 抓取，也不做 GraspNet 的全场景学习型碰撞筛选；
- 状态为 `OK_YOLO`，日志来源为 `[yolo_geometry]`，RViz 标签显示 `YOLO`；
- 适合瓶盖、方块等轮廓清晰、能从上方夹住的小物体；透明、反光、遮挡严重或形状复杂的物体仍建议用 GraspNet。

如果想永久关闭，在 [grasp2.yaml](src/grasp2_demo/config/grasp2.yaml) 的
`/grasp2/vision_node` 下改：

```yaml
use_graspnet: false
```

修改后执行 `colcon build` 并重新启动。该模式下 `enable_topdown_fallback` 不参与判断，
因为几何正上方抓取就是主流程。

### 2.5 停止与急停

```bash
bash ~/grasp2_ws/scripts/stop.sh
# 驱动提供的服务（保持当前位置，优先使用实体急停）：
ros2 service call /grasp2/emergency_stop std_srvs/srv/Empty '{}'
```

最可靠的安全手段永远是**机械臂实体急停按钮**。软件急停不是安全等级认证方案。

---

## 3. ROS 2 接口

所有本项目节点在命名空间 `/grasp2`；相机节点在 `/grasp2_camera`。

### 3.1 视觉节点 `vision_node`

| 方向 | 话题 | 类型 | 说明 |
|---|---|---|---|
| 订阅 | `/grasp2_camera/color/image_raw` | `sensor_msgs/Image` | 彩色图（640x480@30） |
| 订阅 | `/grasp2_camera/depth/image_raw` | `sensor_msgs/Image` | 已 D2C 对齐深度（16UC1） |
| 订阅 | `/grasp2_camera/color/camera_info` | `CameraInfo` | 彩色内参，单独缓存不参与逐帧同步 |
| 订阅 | `/grasp2/feedback/tcp_pose` | `PoseStamped` | 法兰反馈（`tcp_offset=0`） |
| 订阅 | `/grasp2/feedback/joint_states` | `JointState` | 当前 6 关节（用于 IK 可达性过滤） |
| 订阅 | `/grasp2/exec_state` | `String` | 执行中暂停推理 |
| **发布** | **`/grasp2/tcp_pose`** | `PoseStamped` | ★ 抓取中心 TCP 目标（base 系） |
| 发布 | `/grasp2/grasp_info` | `Float32MultiArray` | `[score, width, depth, obj_top, obj_bottom, is_graspnet]`（`is_graspnet=1` 为 GraspNet，`0` 为正上方兜底） |
| 发布 | `/grasp2/vision_status` | `String` | `OK` / `OK_TOPDOWN` / `NO_GRASP` / `WAIT_ARM` / ... |
| 发布 | `/grasp2/markers` | `MarkerArray` | 抓取框、文字、绿色目标箭头 |
| 发布 | `/grasp2/debug_image` | `Image` | 掩码轮廓+夹爪矩形叠加图 |
| 发布 | `/grasp2/seg_image` | `Image` | YOLO 分割半透明图 |
| 发布 | `/grasp2/scene_cloud_base` | `PointCloud2` | 基座系彩色点云（5Hz 限流） |
| 发布 | `/tf` | `TransformStamped` | `base_link → grasp2_camera_color_optical_frame` |

### 3.2 执行节点 `arm_node`

| 方向 | 话题 | 类型 | 说明 |
|---|---|---|---|
| 订阅 | `/grasp2/tcp_pose` | `PoseStamped` | 抓取中心 TCP 目标 |
| 订阅 | `/grasp2/grasp_info` | `Float32MultiArray` | 宽度、物体高度用于防穿桌 |
| 订阅 | `/grasp2/trigger` | `Empty` | 手动触发一轮抓取 |
| 订阅 | `/grasp2/feedback/*` | | 法兰、关节、诊断状态 |
| 发布 | `/grasp2/planned_path` | `MarkerArray` | MoveIt 规划路径（TCP 折线；默认全为青色 OMPL） |
| 发布 | `/grasp2/control/move_j` | `JointState` | MoveIt 50Hz 关节轨迹流（经 `moveit_bridge`）或旧 `use_moveit:=false` 模式目标 |
| 发布 | `/grasp2/control/joint_states` | `JointState` | 夹爪 `name=['gripper']` |
| 发布 | `/grasp2/exec_state` | `String` | `IDLE/RUNNING/DONE/ABORTED:...` |
| 调用 action | `/grasp2/move_action` | `moveit_msgs/MoveGroup` | MoveIt 位姿/关节目标规划（位姿目标由 MoveIt 完成 IK，`plan_only`） |
| 调用 action | `/grasp2/execute_trajectory` | `moveit_msgs/ExecuteTrajectory` | 执行 MoveIt 规划出的轨迹 |
| 调用 service | `/grasp2/apply_planning_scene` | `moveit_msgs/ApplyPlanningScene` | 同步桌面碰撞场景（直达模式不注入物体盒） |
| 调用 service | `/grasp2/compute_cartesian_path` | `moveit_msgs/GetCartesianPath` | 仅旧分段模式使用 |

### 3.3 驱动与夹爪

- `agx_arm_ctrl` 在 `/grasp2` 下提供 `/grasp2/feedback/*`、`/grasp2/control/*` 和
  `/grasp2/enable_agx_arm`、`/grasp2/control_enable`、`/grasp2/move_home`、
  `/grasp2/emergency_stop` 等服务。
- `gripper_node` 仅在 `allow_motion:=true`（且非 `plan_only`）时启动，订阅
  `control/joint_states`，以 200Hz 发送 `0x159` CAN 帧，适配 Piper 夹爪换向死区。
- `moveit_bridge` 提供 `/grasp2/arm_controller/follow_joint_trajectory` action server；
  `move_group` 通过它把时间参数化轨迹按位置/速度做三次 Hermite 重采样为 50Hz `control/move_j`。

---

## 4. 坐标与抓取姿态约定（核心）

1. GraspNet 抓取系 `g`：`X=接近方向`，`Y=两指开合方向`，`Z=X×Y`。
2. 发布的 `/grasp2/tcp_pose` 为**抓取中心 TCP**：
   - 原点：夹爪两指之间的抓持点；
   - 姿态与 Piper 法兰一致：`Z=接近方向`、`Y=两指开合方向`。
3. 固定轴映射：

```text
R_grasp_tcp = [[0, 0, 1],
               [0, 1, 0],
               [-1, 0, 0]]
T_base_tcp  = T_base_grasp @ R_grasp_tcp
```

4. 手眼链（眼在手上）：

```text
T_base_grasp = T_base_flange @ T_flange_cam @ T_cam_grasp
```

5. TCP 到法兰的偏移：

```text
T_base_flange = T_base_tcp @ Trans(0, 0, -tcp_offset_z_m)
```

默认 `tcp_offset_z_m = 0.125m`（指尖约在法兰 +Z 0.1425m，保留约 1.75cm 夹持段）。
`feedback/tcp_pose` 的 `tcp_offset` 必须保持全 0，视觉端将其当作法兰反馈。

---

## 5. 抓取姿态、端点 IK 与 MoveIt 路径规划

### 5.1 支持非垂直抓取，但优先从上方

- `max_tilt_deg: 90`：允许从正上方（0°）到水平侧抓（90°），拒绝从下往上穿桌；
- `tilt_penalty_weight: 0.35`：有效分 `GraspNet分 - 权重 × 倾角占比`，因此相同质量时
  优先接近竖直向下的候选，但不会硬性禁止侧抓；
- `yaw_align_max_deg: 180`：在物体等轴对称时，绕接近轴旋转手腕，使法兰 yaw 接近
  当前腕角，减少腕部大角度旋转和 IK 限位风险；非对称物体可设为 `0~30`。

### 5.2 解析 IK + 数值兜底（视觉预筛与旧模式调试）

> 默认执行链的抓取/抬升/放置 IK 已全部交给 MoveIt/KDL，`arm_node` 不再调用本模块。
> 这里保留 `ik_solver.py` 只用于视觉候选快速预筛和 `moveit_direct_grasp=false` / 旧模式调试。

`ik_solver.py`：

- 根据 pyAgxArm MDH 表做 FK；
- 球腕分解闭式枚举最多 8 组 IK 分支；
- 每个分支经过 Piper 官方关节软限位（硬限位向内 2°）和同源 FK 验算；
- 从合格分支中按“精度 + 距离上一解近 + 离限位远”择优；
- 无闭式解时执行端可用 scipy 约束最小二乘多初值兜底（视觉过滤默认关闭数值兜底，保证速度）。

### 5.3 MoveIt 路径规划与执行（默认）

- **IK 与端点**：默认 `moveit_direct_grasp=true`。`arm_node` 只做目标倾角、工作空间和
  指尖离桌检查，然后把抓取/抬升/放置位姿直接作为 MoveIt 位姿约束发出；IK 由
  MoveIt/KDL 完成，不再调用本项目的解析 IK，也不生成 hover / pre-grasp / 分段下探；
- **路径**：交给 MoveIt 2 `move_group`，使用 OMPL `RRTConnect` 一次规划到位；返回触发前
  位姿使用关节目标约束。`moveit_direct_grasp=false` 时才保留旧的解析 IK + 分段模式；
- **碰撞场景**：`arm_node` 通过 `ApplyPlanningScene` 注入高精度桌面盒（x 从 0.06m
  开始以避开底座，顶面高于 `table_z_m` 3mm）与真实夹爪碰撞网格；直达模式不注入
  物体盒，避免抓取终点自身被粗盒判碰撞。夹爪最低点由三块 STL 碰撞网格的凸包
  支撑函数精确计算，不再只检查理论指尖中心。张爪后会等待 `feedback/joint_states`
  中的 gripper 宽度接近目标（默认 4mm 容差），确保随后 MoveIt 规划看到的已经是
  “张开后”的夹爪碰撞几何，避免规划按窄指计算、执行时宽指扫到桌面；
- **执行链**：`move_group` → `arm_controller/follow_joint_trajectory` →
  `moveit_bridge`（位置/速度三次 Hermite 重采样，50Hz `/grasp2/control/move_j`，
  被调度拖晚时顺延而不跳拍；SG 平滑可选项默认关）→ `agx_arm_ctrl`（运动模式帧
  只在切换/空闲后发送一次；固件速度默认与 `speed_percent` 相同），
  不再依赖固件 `move_p/move_l`；
- **安全**：每步超时/臂状态异常时取消在飞 MoveIt 目标；执行后再用真实关节反馈
  确认收敛；`dry_run=true` 不调用 MoveIt，`plan_only=true` 只规划不执行；
- **可视化**：每段 MoveIt 轨迹规划成功后，用 FK 将关节轨迹转成 TCP 折线，
  追加发布到 `/grasp2/planned_path`（MarkerArray）；默认直达模式四段轨迹均为
  青色 OMPL，旧分段模式才用橙色表示笛卡尔段。`grasp2.rviz` 的 `PlannedPath` 已订阅；
- **回退**：`use_moveit:=false` 恢复旧模式：解析 IK + `path_safe` 采样 +
  `/grasp2/control/move_j`。

### 5.4 正上方兜底（默认关闭，只保留 GraspNet）

`config/grasp2.yaml` 里 `enable_topdown_fallback: false`（默认）：只用 GraspNet，
候选被倾角/碰撞/IK 全筛掉时状态为 `NO_GRASP`，不会退到"正上方几何兜底"。
把它设成 `true` 时，GraspNet 全部候选未通过会用同实例的分割点云估计：

- 顶部 30% 点云水平质心和物体高度范围；
- 水平 PCA 短轴/长轴作为开合方向，枚举两个 180° 方向；
- 开度 = 点云跨度 + 余量（下限 4cm，上限 `width_max`）；
- 仍经过工作空间、指尖防穿桌和 IK 可达性检查。

状态会显示 `OK_TOPDOWN`，日志来源标记为 `topdown_fallback`。

---

## 6. 关键参数（`src/grasp2_demo/config/grasp2.yaml`）

| 参数 | 默认 | 说明 |
|---|---|---|
| `allow_motion`（launch） | `false` | 安全门控；必须显式 `true` 才使能臂并允许控制 |
| `use_moveit`（launch/node） | `true` | 使用 MoveIt 2 路径规划；`false`=旧 IK+`move_j` |
| `plan_only`（launch/node） | `false` | 真实调用 MoveIt 规划但不执行（可配合 `allow_motion=false`） |
| `dry_run`（launch/node） | 随 `allow_motion` | 安全模式强制 true；只打印规划，不调用 MoveIt |
| `auto_execute` | `false` | 默认手动 `/grasp2/trigger` |
| `max_tilt_deg` | `115` | 允许的最大接近倾角（相对竖直向下；瓶盖联调放宽到 115） |
| `tilt_penalty_weight` | `0.35` | 越大越偏好从上方接近 |
| `target_classes` | 空 | 只识别这些 YOLO 类名（逗号分隔）；只抓瓶盖用 `test_tube` |
| `cap_classes` | `test_tube` | 视为瓶盖的 YOLO 类名：启用盖顶面中心估计 + 瓶盖偏移补偿 |
| `cap_top_face_ratio` | `0.15` | 瓶盖只用顶部这一比例高度带估中心/宽度（避免侧面拉偏） |
| `cap_grasp_offset_base` | `[0,0,0]` | 瓶盖抓取点 base 系微调（抓太前→x 调负） |
| `conf_min` | `0.06` | YOLO 置信度阈值（白盖 conf 低，0.45 会漏检） |
| `mask_dilate_px` | `5` | YOLO 掩码外扩像素数 |
| `approach_check_dist` | `0.02` | 预接近点 IK 预筛距离 |
| `ws_box` | `[0.05,0.65,-0.20,0.10,0,0.65]` | 最终目标许可盒 |
| `grasp_offset_base` | `[0.012,0,0.02]` | GraspNet 抓取点 base 系补偿 |
| `use_graspnet` | `true` | `false`=不加载 GraspNet，只用 YOLO 掩码点云做正上方几何抓取 |
| `score_min` | `0.05` | GraspNet 分数阈值 |
| `width_min/max` | `0.015/0.095` | Piper 夹爪开度范围（m） |
| `tcp_offset_z_m` | `0.125` | 抓取中心 TCP 到法兰 +Z 距离 |
| `table_z_m` | `0.0` | 桌面在 `base_link`/`world` 下的高度 |
| `moveit_planner_id` | `RRTConnect` | OMPL 规划器（可选 `RRTstar` / `PRMstar` 等） |
| `moveit_allowed_planning_time` | `2.5` | 位姿无 IK 时的最长规划等待（秒），避免每次先停顿 8s |
| `moveit_direct_grasp` | `true` | 纯 MoveIt 位姿目标 IK+规划直接到抓取位，不再分段 |
| `moveit_goal_pos_tol_m` / `moveit_goal_ang_tol_deg` | `0.003` / `2.0` | MoveIt 位姿目标容差，避免从球面下沿取解 |
| `moveit_use_cartesian` | `true` | 仅 `moveit_direct_grasp=false` 的旧分段模式使用 |
| `moveit_velocity_scale` | `0.15` | launch 按 `speed_percent/100` 覆盖 |
| `moveit_bridge.ctrl_rate` | `50` | MoveJ 关节流频率（50Hz 已实测丝滑；100Hz 反而更抖） |
| `moveit_bridge.max_step_deg` | `3.0` | 单拍最大关节变化（50Hz×3°=150°/s 上限），超限统一时间缩放 |
| `moveit_bridge.smooth_enabled` | `false` | 零相位 Savitzky-Golay 平滑（可选；实测默认关） |
| `moveit_bridge.smooth_window_s` | `0.12` | 平滑窗口时长（秒） |
| `moveit_bridge.smooth_max_dev_deg` | `1.0` | 平滑相对原轨迹的最大关节偏差（度），超限自动回缩 |
| `moveit_bridge.start_blend_s` | `0.20` | 轨迹首点与反馈不一致时的平滑起步时长 |
| `table_box_size` / `table_box_center_x` | `[0.70,1.20,0.05]` / `0.41` | 桌面盒覆盖 x=0.06~0.76m，避开 base_link |
| `table_drop` | `-0.003` | 负值=盒顶高于 `table_z_m` 3mm，防止路径贴桌/穿桌 |
| `tip_clearance_m` | `0.005` | 终点夹爪碰撞网格最低点需高于桌面的余量 |
| `finger_low_z_margin_m` | `0.010` | 网格加载失败时解析回退模型的保守余量 |
| `gripper_open_confirm_tol_m` | `0.004` | 直达模式等张爪实际宽度到位的容差 |
| `auto_cooldown_s` | `1.0` | 自动循环下一轮的冷却时间（原 5s 会造成明显停顿） |
| `gripper_open_settle_s` | `0.10` | 张爪最短等待；仍会等实际宽度到位 |
| `stable_s`（arm_node） | `0.25` | 每段 MoveIt 到位后的稳定确认时间（原 0.4s） |
| `moveit_bridge.wait_for_convergence` | `false` | 桥接只负责下发轨迹，最终收敛统一由 arm_node 检查 |
| `hover_dist` / `approach_dist` | `0.12` / `0.08` | 仅 `moveit_direct_grasp=false` 的旧分段模式使用 |
| `ik_continuity_max_deg` | `120` | 仅旧分段模式的端点同分支约束 |
| `show_planned_path` | `true` | 发布 `/grasp2/planned_path` 规划路径 MarkerArray |
| `approach_segments` | `1` | 仅旧分段模式使用 |
| `lift_dist` | `0.12` | 抓后抬起高度；原姿态无 IK 时自动带 10~30° 小倾角或缩短 |
| `place_pose` | `[0.30,0,0.04,180,0,180]` | TCP 放置位姿（m/deg）；pitch=0 竖直向下；z 仅作兜底（见下） |
| `place_z_follow_grasp` / `place_z_clearance_m` | `true` / `0.003` | 放置 z 跟随抓取 TCP 高度（放回桌面），再抬 3mm 轻放 |
| `place_keep_grasp_orientation`（arm_node） | `true` | 放置沿用抓取倾角，不强制转回 `place_pose` 的竖直 |
| `place_lock_yaw`（arm_node） | `true` | `true`=只绕 base Z 转正，把末端 yaw 锁定为 `place_pose` 的 yaw；`false`=沿用抓取 yaw |
| `place_hover_dist` | `0.08` | 放置点正上方悬停距离；随后笛卡尔竖直下放/抬起 |
| `speed_percent`（launch） | `15` | 建议真机先用 `10`；同时作用于 MoveIt 轨迹与固件速度 |
| `firmware_speed_percent`（launch） | 空 | 空=与 `speed_percent` 相同（已验证平滑）；显式填 100 才解耦（实测更抖） |
| `gripper_force` | `1.5` | 夹持力（N） |
| `ik_check_max` | `8` | 每实例最多检查的候选数 |
| `ik_allow_numerical_fallback`（视觉） | `false` | 仅视觉候选筛选/旧模式；默认执行链的 IK 由 MoveIt 完成 |
| `enable_topdown_fallback` | `false` | `false`=只用 GraspNet（全被筛掉就 NO_GRASP）；`true`=退到正上方兜底 |

全部参数均在 YAML 中逐行注释，可用 `ros2 param set` 在线调整，或改 YAML 后重启。

> 配置文件的节点键必须写成命名空间下的完整名：`/grasp2/vision_node`、
> `/grasp2/arm_node`、`/grasp2/moveit_bridge`、`/grasp2/gripper_node`。只写
> `vision_node:` 等短名时，ROS 2 Jazzy 在 `/grasp2` 命名空间下不会匹配，节点会悄悄
> 使用代码默认值。

---

## 7. 离线自检（不动机械臂）

```bash
source ~/grasp2_ws/setup.bash

# 只做资源/IK/规划自检
python3 ~/grasp2_ws/scripts/selftest.py

# 额外跑离线 YOLO + GraspNet + 手眼矩阵（使用 test_data/live_capture.npz）
python3 ~/grasp2_ws/scripts/selftest.py --vision
```

自检不发布任何 ROS 控制话题，也不会向 CAN 发送命令。`--vision` 样例包含一帧
Dabai DC1 彩色/深度图和当时法兰位姿；移动相机安装后该样例只用于检查推理链，
真实抓取仍应在现场确认。

---

## 8. 文档索引

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)：完整数据流、TF、抓取系推导、MoveIt 规划/执行链、安全逻辑、状态机。
- [`docs/DEPLOY.md`](docs/DEPLOY.md)：新电脑部署、CUDA 算子编译、外设和标定。
- [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md)：相机同步、USB BUSY、重复驱动、夹爪零点/硬件链路、IK/MoveIt 等问题。
- [`docs/SAFETY.md`](docs/SAFETY.md)：真机操作安全清单和已知限制。
- [`calib/README.md`](calib/README.md)：手眼标定文件格式和校验说明。
- [`THIRD_PARTY.md`](THIRD_PARTY.md)：内置第三方组件来源、许可证与修改说明。

---

## 9. 当前限制

- 这是**最小可运行教学 Demo**，不是工业安全认证系统；
- 不含完整环境感知/动态障碍物跟踪/力控碰撞检测或多目标任务调度；
- 默认直达模式的 MoveIt 规划场景由桌面盒 + 夹爪/机械臂真实碰撞网格构成（有意关闭
  octomap，不注入目标物体盒），不是完整环境重建；遮挡区域和桌下区域不可见；
- 桌面盒只覆盖 x=0.06~0.76m，底座区域刻意留空以避免 `base_link` 误碰撞；若现场
  桌面高度变化，必须同步修改 `table_z_m`；
- GraspNet 碰撞检查使用相机可见点云近似夹爪体积，与 MoveIt 场景盒相互独立；
- 质量较差的透明/反光物体深度可能缺失，需要改善光照或换深度模式；
- 机械臂工作空间、桌面高度、相机安装/手眼标定和夹爪硬件状态必须在现场核实。

---

## 10. 代码与文档维护约定

- **模块级说明**：`src/grasp2_demo/` 与 `scripts/` 下的每个 Python 源文件开头都有
  module docstring，说明该文件的输入、输出、关键假设和安全边界；
- **类/函数注释**：所有类与函数（含嵌套辅助函数）均有 docstring；坐标变换、碰撞检查、
  MoveIt 状态机、夹爪时序等非直观逻辑另有行内中文注释；
- **脚本与配置**：根目录 `setup.bash`、`scripts/*.sh`、`config/grasp2.yaml` 均带分段/逐项注释；
- **第三方代码**：`src/OrbbecSDK_ROS2/`、`src/agx_arm_ros/`、`third_party/` 保留上游
  实现与原许可证；本项目只维护 `THIRD_PARTY.md` 中列出的集成/补丁说明；
- **提交前自检**：修改代码后至少跑一次
  `python3 scripts/selftest.py`（离线、不碰机械臂）与 `python3 scripts/preflight.py`
  （按现场硬件情况，可能提示未接相机/CAN）。

### 10.1 提交到 GitHub

仓库根目录已配置 `.gitignore`（忽略 `build/`、`install/`、`log/` 等本机产物）与
`.gitattributes`（统一文本换行、标记二进制资产）。首次推送示例：

```bash
git remote add origin git@github.com:lin29-1/grasp2_ws.git
git push -u origin main
```

> 模型/权重文件（约 18 MB）已直接包含在仓库中，无需 Git LFS；若后续增加更大的
> 模型文件，建议改用 Git LFS 并同步更新本说明。
