# 故障排查

先运行只读检查：

```bash
source ~/grasp2_ws/setup.bash
python3 ~/grasp2_ws/scripts/preflight.py
python3 ~/grasp2_ws/scripts/selftest.py --vision
```

下面按现象列出最常见原因与处理方式。

## 1. `package 'grasp2_demo' not found`

- 终端没有 source 工作空间：
  ```bash
  source ~/grasp2_ws/setup.bash
  ```
- 新电脑尚未 build：
  ```bash
  cd ~/grasp2_ws
  set +u && source /opt/ros/jazzy/setup.bash && set -u
  colcon build --symlink-install
  ```
- 从别的机器拷了 `install/` 但没重新 build（错误做法）：删除 `build install log` 后重编译。

## 2. 相机打不开：`uvc_open ... res-6` / `OB_USB_STATUS_BUSY`

同一台机器上已经有进程占用 Dabai DC1，例如 Orbbec Viewer、旧 `grasp_ws` 的相机、
或另一个本工作空间 launch。

```bash
pgrep -af 'orbbec|camera_container'
# 停止占用进程后重试
```

本 demo 相机使用 `camera_name=grasp2_camera`，话题为 `/grasp2_camera/...`。
若明确已有可用相机驱动，可复用：

```bash
ros2 launch grasp2_demo demo.launch.py start_camera:=false
```

但此时需要把 `config/grasp2.yaml` 中的 `image_topic/depth_topic/camera_info_topic/
depth_info_topic/point_cloud_topic` 以及 `camera_frame` 改成现有驱动的话题/帧名。

## 3. 视觉一直 `WAIT_CAMERA`

先看相机话题是否真的有帧：

```bash
ros2 topic hz /grasp2_camera/color/image_raw
ros2 topic hz /grasp2_camera/depth/image_raw
ros2 topic hz /grasp2_camera/color/camera_info
```

常见原因：

1. **相机占用**：驱动打不出流，见上一节；
2. **timestamp 不同步**：实测 Dabai 驱动的 `CameraInfo` 时间戳可能比图像滞后约
   0.3s。视觉节点已把 `CameraInfo` 从逐帧同步器中移出，单独缓存；如果仍使用旧代码，
   请同步本仓库版本。
3. 深度与彩色分辨率不一致且 `depth_registration=false`：本 launch 已固定
   `depth_registration:=true`、彩色 640x480、原生深度 640x400；
   如复用外部相机，确认输出已对齐到彩色。

## 4. 检测周期很慢、目标时常失效

- 当前设计是单线程 executor：YOLO+GraspNet 每周期约 0.7~1.5s；
- `detect_period` 必须略大于典型耗时（默认 1.5s）。若设为 0.1~0.5s，定时器会在
  推理结束后立刻再次就绪，导致反馈与相机回调被饿死，表现为 `WAIT_ARM/NO_GRASP`；
- 高频率反馈订阅队列已是 depth=1，避免积压旧消息；
- 多实例时每个实例都会跑一次 GraspNet；如果只抓一个类别，可在 YAML 设置：
  ```yaml
  target_classes: red_block
  ```

## 5. 视觉 `NO_GRASP` 或 `NO_GRASP_VIS_ONLY`

按顺序检查：

1. **`WAIT_ARM`**：没有新鲜 `/grasp2/feedback/tcp_pose`，手眼无法求 base 位姿。
   - 检查 `start_arm=false` 时这是预期（只做可视化，不发布可执行目标）；
   - 检查 `/grasp2/feedback/tcp_pose` 是否在发（200Hz）：
     ```bash
     ros2 topic hz /grasp2/feedback/tcp_pose
     ```
2. **`NO_TARGET`**：YOLO 没识别到；降低 `conf_min`、换模型或检查 `target_classes`。
3. **候选全部被滤掉**：
   - `max_tilt_deg` 过小：默认 90 允许到水平侧抓；
   - `max_tilt_deg` 过大（>90）会让 GraspNet 从下往上穿桌的候选进入；
   - `score_min` 过高或透明物体分数低：可降到 0.03~0.05；
   - `width_min/max`、`ws_box`、指尖离桌检查、IK 可达性都可能淘汰候选。
4. **GraspNet 权重与点云不匹配**：确认 `weights/checkpoint-rs.tar` 存在且 GraspNet
   日志显示 `epoch=18`；`--vision` 离线样例可验证推理链。
5. **正上方兜底**：正常 GraspNet 无可行候选时，默认启用 `enable_topdown_fallback`，
   状态变为 `OK_TOPDOWN`。如你希望必须使用 GraspNet，可设 false。

## 6. 重复臂驱动 / 多主控制

**最危险的问题**：同一 `can0` 上有多个 `agx_arm_ctrl_single` 时，每个进程都会
接收同一命令并写入总线，可能造成重复或冲突控制。`arm_node` 在真机触发前会扫描
进程表，发现其它工作空间的驱动/夹爪进程时拒绝运动：

```text
检测到其他工作空间的 Piper 驱动/夹爪进程，拒绝真机运动
```

处理：

```bash
pgrep -af 'agx_arm_ctrl_single|gripper_node'
# 停止旧工作空间（例如旧 grasp_ws）的全部进程，仅保留当前一套
```

## 7. 夹爪不回零 / 不回零就不动

Piper AGX 夹爪上电后 `0x2A8` 状态 byte6 的 bit7 = `homing`：

- 为 0 时，部分固件会忽略位置指令；
- 每次断电重启后重新执行：
  ```bash
  source ~/grasp2_ws/setup.bash
  python3 ~/grasp2_ws/scripts/gripper_zero.py --can can0
  python3 ~/grasp2_ws/scripts/gripper_zero.py --check --can can0
  ```

`gripper_zero.py` 步骤：失能 → 手捏拢两指 → 发 `0x159` `set_zero=0xAE` → 检查
`0x476` 应答和 `0x2A8` homing 位 → 自动张开/闭合自检。

### 7.1 零点命令应答成功，但 homing 一直为 0

**实测判断方法：**

1. 零点应答 `0x476` 数据 `75 01 ...`（byte0=0x75, byte1=1）说明控制器接受了设置；
2. 看 `0x2A8`：`struct.unpack('>ihBB', data)` 中：
   - byte0~3：开度（µm）
   - byte4~5：力（mN）
   - byte6 bit6：驱动使能，bit7：homing
3. **先做实际开合测试再下结论**：实测本机某次标定后 `0x2A8` 的 bit7 仍为 0，
   但在官方臂驱动初始化并发送 200Hz 开合命令后，夹爪开度能从 87mm 跟随到 36mm；
   这属于“homing 标志不可靠但夹爪可用”。只有当驱动使能（byte6 bit6=1）且持续发送
   开合命令，**开度仍完全不变、力矩接近 0** 时，才按下面的硬件/接插件链路排查。

排查顺序：

1. 断电，检查并重插手腕处航空插头，确认针脚无退针/弯针/虚接；
2. 重新上电，先跑 `scripts/gripper_zero.py --check --can can0`；
3. 用官方示教器/App 单独控制夹爪，排除主控和 ROS 因素；
4. 仍不动：怀疑夹爪驱动板/编码器/电机线，联系 AgileX 售后；
5. 机械臂本体控制、YOLO、GraspNet、IK 和 `move_j` 流程不受夹爪故障影响；
   若夹爪确实无法动作，可先用 `allow_motion:=false dry_run` 验证视觉/IK，或只做无夹持
   的受控空跑，禁止在物体附近强行下探。

### 7.2 夹爪有动作但单条命令被忽略

部分固件存在 13~19mm 换向死区。官方驱动只发单条 `0x159` 时可能反馈冻结。
本项目 `gripper_node` 在 `allow_motion:=true` 时自动启动，以 200Hz 连续下发并采用
单调虚拟目标 + 力斜坡。确认它在运行：

```bash
ros2 node list | grep gripper_node
ros2 topic echo /grasp2/gripper_ctrl_state
```

## 8. IK 失败 / J5 限位 / 路径不安全

`arm_node` 的日志会明确给出：`规划失败: ...` 或 `ABORTED:...`。

常见原因与处理：

- **目标本身不可达**：调整 `ws_box`、物体位置或 `ready_joints_deg`；
- **J5 ±70° 导致高位竖直姿态不可达**：
  - 默认 `place_pose` 为竖直向下的 `[0.30,0,0.10,180,0,180]`（竖直向下最高 TCP z≈0.12m）；
  - 修改 `place_pose` 后先跑 `selftest.py`；
  - 提升段有 10~30° 小倾角回退（只在提升，不改最终抓取姿态）；放置悬停也会自动带最小可行倾角；
  - 可以增大 `max_tilt_deg` 让视觉选更斜的抓取；
- **腕部 yaw 跨 ±180° 路径长**：
  - 视觉默认 `yaw_align_max_deg=180` 会绕接近轴对齐当前腕角；
  - 非对称物体可设 30° 左右，或改选另一抓取；
- **路径穿过 `path_box` / 指尖低于桌面**：
  - 直达模式下由 MoveIt 桌面碰撞盒 + 真实夹爪网格保护；旧模式才走 `path_safe`；
  - 先检查 `table_z_m` 是否等于真实桌面，再看 `table_drop`：默认 `-0.003` 表示
    规划桌面顶面高于标定桌面 3mm；若误设回 `0.02`，MoveIt 会允许指尖进入桌面 2cm；
  - 不要随意扩大 `path_box` 或把 `table_drop` 改成正数，否则会降低碰撞保护。

## 9. 目标过期、trigger 被拒

- 视觉状态必须为 `OK` / `OK_TOPDOWN`，且 `max_target_age_s` 内收到新鲜目标；
- 默认检测周期 1.5s、`max_target_age_s=5s`，正常手动触发不会过期；
- 如果视觉周期超过 5s（例如修改了 `num_point`、插了其他实例），按提示调大
  `max_target_age_s`，或减少 `target_classes` 只保留目标类。

## 10. RViz 空白 / 点云方向错 / 机械臂不动

1. 确认 Fixed Frame 是 `base_link`（RViz 配置已设置）；
2. 确认 TF：
   ```bash
   ros2 run tf2_ros tf2_echo world base_link
   ros2 run tf2_ros tf2_echo base_link flange_link
   ros2 run tf2_ros tf2_echo base_link grasp2_camera_color_optical_frame
   ```
3. 点云来自 `/grasp2/scene_cloud_base`（已在 base 系，5Hz 限流），不是相机原始点云；
4. 机械臂模型来自 `/grasp2/robot_description`，需要 `start_arm=true` 且 RSP 正常；
5. 多次 launch 会产生同名 TF/节点冲突——同时只保留一套项目进程；
6. **机械臂模型姿态不对/不随真实关节运动**：本项目为兼容 MoveIt 使用 URDF
   原生帧（`world → base_link → link1..6`），没有 TF 前缀。RViz RobotModel 的
   `TF Prefix` 应留空，Fixed Frame 设为 `base_link`。当前 `rviz/grasp2.rviz`
   已修正；如果手动新建 RViz，请照此设置。

## 10.1 MoveIt 规划失败 / `plan_only` / 桥接

- **先确认 MoveIt 栈在跑**：
  ```bash
  ros2 node list | grep -E 'move_group|moveit_bridge'
  ros2 action list | grep -E 'move_action|follow_joint_trajectory'
  ros2 service list | grep -E 'apply_planning_scene|compute_cartesian_path'
  ```
- **`plan_only:=true` 不动作但会真实调用 MoveIt**（需要新鲜 `/grasp2/feedback/joint_states`）：
  ```bash
  ros2 launch grasp2_demo demo.launch.py plan_only:=true
  bash scripts/grasp.sh
  ```
  如果连关节反馈都没有，会直接拒绝触发；先查驱动/RSP。
- **`move_group` 日志出现**
  `No 3D sensor plugin(s) defined for octomap updates`：这是有意关闭 octomap
  （改用高精度桌面盒 + 夹爪真实网格）后的正常提示，不影响规划。
- **MoveIt 位姿规划失败 / `Unable to sample any valid states for goal tree`**：
  默认直达模式下，抓取/抬升/放置都作为 MoveIt 位姿约束提交，由 MoveIt KDL IK 与
  OMPL 求解；日志出现 `MoveIt 位姿规划失败` 表示该位姿不可达或规划失败。先检查
  目标是否靠近工作空间边界、`moveit_goal_pos_tol_m=0.003` /
  `moveit_goal_ang_tol_deg=2.0` 是否过严，以及 RViz/规划场景中的桌面碰撞。抬升失败
  时程序会自动尝试更短的抬升高度，仍失败才中止。
- **下降时顶到桌面 / 路径贴桌**：
  1. 先用 `plan_only:=true` 复现并确认状态最终为 `DONE`；
  2. 检查 `table_z_m` 是否与现场桌面一致，默认桌面碰撞盒顶面 = `table_z_m - table_drop`
     = `+3mm`（`table_drop=-0.003`）；旧值 `0.02` 会让盒顶落到桌面下 2cm；
  3. 检查 `table_box_size=[0.70,1.20,0.05]`、`table_box_center_x=0.41`，盒的 x 范围
     应为 0.06~0.76m，避免底座与桌面盒误碰，同时覆盖全部抓取区；
  4. 确认 `moveit_goal_pos_tol_m` 没有被放宽到 5~10mm；默认 3mm，防止目标从球面
     下沿取解而额外下沉；
  5. 若实际桌面比标定高，直接增大 `table_z_m`，不要通过扩大 `ws_box` 规避；
  6. 夹爪最低点由 `gripper_clearance.py` 读取三块 STL 凸包计算，网格加载失败才会回退
     到解析模型并扣 `finger_low_z_margin_m=0.010`；
  7. 直达模式必须在张爪实际宽度到位后才开始 MoveIt 规划（日志前缀 `张开夹爪 …（夹爪
     已确认）`）。若一直等不到确认，检查 `/grasp2/feedback/joint_states` 是否含
     `gripper` 字段及夹爪 CAN 状态；此时不会带着未展开的指爪继续下降。
- **整体过程停顿/不够流畅**：
  - 先看 `arm_node` 日志的每个“✓ … 到位(MoveIt)”与下一动作时间差：
    - 正常夹爪闭合约 1.0~1.1s、释放约 0.7s，这是机械动作时间；
    - 若每段 MoveIt 轨迹结束都额外停 0.7s 左右，说明旧的 bridge + arm_node 双重
      settle 仍在生效；当前默认 `wait_for_convergence=false` + `stable_s=0.25`
      已只保留一次闭环等待；
    - 若自动循环每轮之间等多秒，检查 `auto_cooldown_s`（当前默认 1.0s）；
    - 若循环开始先等张爪 0.5~0.9s，检查是否仍把 `gripper_release_width` 设为
      0.09 而 `gripper_open_settle_s` 仍大于 0.1；当前直达模式会让张爪目标不低于
      上一轮释放宽度，连续循环时通常无需重新收拢/张开。
  - `moveit_allowed_planning_time` 已从 8s 降为 2.5s；若某段停顿固定在 2.5s，
    说明该位姿仍无 IK，查 `Unable to sample any valid states for goal tree`，
    不要只靠继续加时。
- **闭爪后停顿几秒才抬起**：
  - 不是夹爪闭合慢（正常约 1.0~1.1s），而是抓取后的抬升位姿没有 IK：MoveIt
    会先等满 `moveit_allowed_planning_time`，失败后才自动改用更短抬升高度；
  - 最新默认已将 `lift_dist` 从 `0.12` 调为 `0.10m`，并把
    `moveit_allowed_planning_time` 降为 `2.5s`；本机实测 0.10m 位姿通常
    `<0.2s` 即可规划成功，不会再出现每轮约 8s 的停顿；
  - 日志出现 `抬升目标改用较短距离 0.10m` 即表示触发了旧的 0.12m 失败回退；
  - 若 0.10m 仍失败，会自动依次尝试 0.08 / 0.05m；若服务迟迟无结果，再检查
    MoveIt 日志中的 `Unable to sample any valid states for goal tree`。
- **MoveIt 动作“突然冲过去/抖动”**：确认使用的是当前版本的 `moveit_bridge`
  （50Hz `/grasp2/control/move_j`，三次 Hermite 重采样）以及已重新编译的
  `agx_arm_ctrl`。旧实现逐关节写 CPV，会在每 20ms 重发 6 次运动模式帧，反复打断
  固件平滑规划；新实现只在模式切换或空闲 >0.75s 后发送一次 `0x151` 模式帧。
- **`arm_controller` 找不到 / 轨迹不执行**：确认 `/grasp2/moveit_bridge` 已启动；
  真机执行需要 `allow_motion:=true`（launch 才把 `allow_trajectory_execution` 置 true）。
  `plan_only:=true` 时 `allow_trajectory_execution` 为 false 是预期，MoveIt 仍会完成规划，
  但不执行。MoveIt 执行会发给 `moveit_bridge`，再由它发布 `/grasp2/control/move_j`。
- **`MoveGroup` 日志提示** `Execution of motions should always start at the robot's current state`：
  旧版 combined plan+execute 的提示；当前实现已拆成 `MoveGroup(plan_only)` +
  `ExecuteTrajectory`，若仍看到请确认不是旧的编译产物/旧进程。
- **看不到规划路径**：确认 RViz `Displays` 中 `PlannedPath` 已启用（话题
  `/grasp2/planned_path`，MarkerArray）；用 `ros2 topic echo --once /grasp2/planned_path`
  可确认有数据。路径是 TCP 折线；默认直达模式 4 段均为青色 OMPL，旧分段模式的
  笛卡尔段才是橙色；每轮开始会先清空，`plan_only:=true` 时可完整看到本轮路径而不动臂。
- **不想用 MoveIt**：`ros2 launch grasp2_demo demo.launch.py use_moveit:=false`，
  回退旧解析 IK + `/grasp2/control/move_j` 模式。

## 11. RMW / SHM 报错

大量出现：

```text
RTPS_TRANSPORT_SHM Error: Failed init_port fastrtps_port7000: open_and_lock_file failed
```

通常是之前进程异常退出留下 `/dev/shm/fastrtps_*` 或 ROS CLI daemon 缓存损坏：

```bash
# 先确保所有 ROS 进程已停止
ros2 daemon stop
ros2 daemon start
# 若仍异常：确认无任何 ros2 节点后，清理无主的 /dev/shm/fastrtps_*
ls -l /dev/shm/fastrtps_* 2>/dev/null
```

不要清理仍被活进程占用的共享内存；更稳妥是重启 ROS 进程后再试。
本项目的 `scripts/stop.sh` 只停止本工作空间节点。

## 12. GraspNet / CUDA 相关

- `libc10.so: cannot open shared object file`：必须 **先 import torch，再 import
  pointnet2**；`graspnet.py` 已按这个顺序实现。纯检查时可：
  ```bash
  python3 -c 'import torch; import sys; sys.path.append("/path/to/graspnet-baseline/pointnet2"); import pointnet2._ext; print("ok")'
  ```
- `Unsupported .version 9.x`：PyTorch CUDA 与 pip `nvidia-cuda-nvcc/crt/nvvm/cccl`
  版本不一致；重新执行 `scripts/build_graspnet_ops.sh`，它会按 torch CUDA 主版本安装一致组件；
- GPU 无响应/很慢：检查 `nvidia-smi` 是否被其它 Python 进程占用；确保没有残留旧
  `vision_node`（旧项目曾出现单个进程占满多核 CPU）；
- 新电脑直接拷了旧 `.so`：必须删除用户 site 的 `pointnet2*`/`knn_pytorch*` 后重新编译。

## 13. 透明/反光物体没有深度

GraspNet 依赖深度点云，透明试管可能产生大量 0 深度：

- 调大 `mask_dilate_px` 保留边缘点；
- 降低 `score_min`（例如 0.03）；
- 改善打光/背景，避免强反光；
- 若深度仍严重缺失，本 demo 不会凭空估计形状，应换传感器或增加先验模型。
