# 架构与算法说明

本文解释 `grasp2_demo` 为什么这样分层、每个坐标变换的含义，以及安全限制放在哪里。

## 1. 节点划分

```text
┌──────────────────────────┐       /grasp2_camera/color/image_raw
│ orbbec_camera (C++)      │───────/grasp2_camera/depth/image_raw
│ Dabai DC1 官方驱动        │       /grasp2_camera/color/camera_info
└──────────────────────────┘
              │
              ▼
┌──────────────────────────┐       /grasp2/feedback/tcp_pose
│ vision_node (Python)     │◄──────/grasp2/feedback/joint_states
│ YOLO-seg + GraspNet      │
│ 手眼变换 + 端点 IK 筛选    │
└──────────────┬───────────┘
               │ /grasp2/tcp_pose  (PoseStamped)
               ▼
┌──────────────────────────┐
│ arm_node (Python)        │  目标安全门控（默认不做解析 IK）
│ MoveIt 规划/执行状态机      │
└───┬───────────────┬──────┘
    │ MoveGroup     │ ApplyPlanningScene
    │ (位姿/关节目标) │ (桌面 + 夹爪碰撞)
    ▼               ▼
┌──────────────────────────┐       /grasp2/arm_controller/follow_joint_trajectory
│ move_group (MoveIt 2)    │───────► moveit_bridge ──► /grasp2/control/move_j (50Hz)
│ KDL IK + OMPL + 桌面碰撞  │
└──────────────────────────┘
               │
               ▼
┌──────────────────────────┐       /grasp2/feedback/*
│ agx_arm_ctrl + pyAgxArm  │◄──────/grasp2/control/*
│ Piper 官方 CAN 驱动       │
└──────────────────────────┘
               ▲
               │ 200Hz 0x159（可选）
┌──────────────┴───────────┐
│ gripper_node (Python)    │  仅 allow_motion=true 且非 plan_only 启动
│ 固件换向死区流式控制       │
└──────────────────────────┘
```

- **视觉节点** 把“推理”和“运动控制”完全分开，只发布目标位姿，不直接控制臂。
- **执行节点** 默认是纯 MoveIt 直达模式：抓取/抬升/放置使用 MoveIt 位姿约束，由
  MoveIt/KDL 完成 IK、OMPL 完成路径规划，不再调用解析 IK，也不构造 hover/pre-grasp
  分段。`use_moveit=false` 仅保留作旧模式调试回退。`dry_run` 只打印离线规划，
  `plan_only` 会真实调用 MoveIt 但不执行；所有门控在它这一层统一实施。
- **MoveIt 栈** 包含 `move_group`、`moveit_bridge` 和统一 URDF 的 `robot_state_publisher`。
  `move_group` 通过 `arm_controller/follow_joint_trajectory` 把轨迹交给 `moveit_bridge`，
  后者用轨迹速度做三次 Hermite 插值，按 50Hz 发布 `/grasp2/control/move_j` 给驱动。
- **官方臂驱动** 保持原样，使用 `/grasp2` 命名空间隔离；`tcp_offset` 固定为全 0，所以
  `/grasp2/feedback/tcp_pose` 是真正的**法兰位姿**，与手眼标定基准一致。

## 2. 单线程 executor 与消息同步（重要）

视觉节点采用最简的**单线程 `rclpy.spin`**：

- 单次检测耗时约 0.7~1.5s（YOLO 约 10~50ms，GraspNet 每实例约 0.2~0.4s）；
- `detect_period` 设为 `1.5s`，略大于典型推理耗时，避免定时器连续就绪把相机/反馈
  回调饿死；
- 高频率反馈（200Hz）订阅队列深度为 1，防止推理后积压大量旧反馈；
- 推理期间机械臂不动（视觉也监视 `exec_state=RUNNING` 并暂停识别），因此反馈
  允许 3s 的最大年龄，安全且避免引入多线程与 Ultralytics 的兼容问题；
- `camera_info` **不参与**逐帧同步。实测 Dabai 驱动的 `CameraInfo` 时间戳可能比图像
  滞后约 0.3s，所以只同步彩色图与深度图（允许 0.20s 时间差），内参单独缓存。

## 3. 坐标系推导

### 3.1 相机光学系约定

Orbbec 彩色/对齐深度光学系：

```text
X 向右，Y 向下，Z 向前（观察方向）
```

彩色和深度由驱动做 `depth_registration=true` 对齐到彩色分辨率（640x480）；
`/grasp2_camera/depth/image_raw` 与彩色同一像素平面，因此 GraspNet 直接用彩色内参 `K`。

### 3.2 GraspNet 抓取系

`graspnetAPI` 约定（`plot_gripper_pro_max` 几何）：

```text
X：夹爪接近方向（从掌心指向指尖）
Y：两指开合方向
Z：X × Y（右手系）
```

GraspNet 输出 `rotation_matrix` 的列即这三个轴，平移是抓取中心在相机系下的位置。

### 3.3 Piper 法兰 / TCP 姿态系

URDF 中 Piper 法兰系：

- `+Z`：从法兰指向夹爪指尖；
- `Y`：两指开合轴（gripper_link1/2 沿 ±Y 移动）；
- `X`：右手补全。

因此 GraspNet 抓取系到 Piper 法兰姿态系的固定映射为：

```text
R_grasp_tcp = [[ 0, 0, 1],
               [ 0, 1, 0],
               [-1, 0, 0]]
```

即：

```text
TCP_X = -grasp_Z
TCP_Y =  grasp_Y
TCP_Z =  grasp_X（接近方向）
```

### 3.4 发布的 `/grasp2/tcp_pose` 是什么？

我们定义的 TCP 是**抓取中心**：

- 原点：两指之间的夹持中心；
- 姿态：与法兰相同（Z 为接近方向，Y 为开合方向）。

视觉端计算：

```text
T_base_grasp = T_base_flange @ T_flange_cam @ T_cam_grasp
T_base_tcp   = T_base_grasp @ R_grasp_tcp
```

所以 `/grasp2/tcp_pose` 是“夹爪夹持中心应该位于哪里、从哪个方向伸进去”。

Piper 法兰原点在抓持中心沿 TCP 的 `-Z` 方向 `d` 米处：

```text
T_base_flange_target = T_base_tcp @ Trans(0, 0, -d)
```

`d = tcp_offset_z_m` 是配置项（默认 `0.125m`）。URDF 指尖距法兰约
`0.0045 + 0.138 = 0.1425m`，所以抓持中心在指尖上方约 17.5mm，
适合把物体夹在两指较长的指垫段中。

### 3.5 手眼标定

默认 `calib/hand_eye.yaml` 是 `T_flange_cam`（眼在手上）：

```text
T_cam = position_cam_in_flange，R_cam = 相机轴在法兰系下的姿态
```

视觉节点同时兼容旧格式 `T_base_camera.matrix`（若 `mode=eye_in_hand`，其语义仍是
`T_flange_cam`）。新装/重新固定相机后必须重新标定，不能假定本目录旧标定仍准确。

## 4. 视觉处理流水线（`vision_node.py`）

每个 `detect_period` 周期：

1. 取最新同步的彩色图 + 毫米深度 + 缓存内参；无新鲜法兰反馈时仍可做可视化，
   但**绝不发布** `/grasp2/tcp_pose`（状态 `WAIT_ARM`）。
2. YOLO 分割：
   - 默认过滤模型全部类别，也可通过 `target_classes: test_tube,red_block` 过滤；
   - 按置信度降序处理全部实例。
3. 每个实例：
   - 从 YOLO mask 多边形构造二值掩码并膨胀 `mask_dilate_px`；
   - 若 `use_graspnet=false`：不加载 GraspNet，跳过下面 GraspNet 步骤，直接用
     `cloud_from_depth()` 得到掩码点云，并调用 `_topdown_fallback(source='yolo_geometry')`
     完成正上方几何抓取（顶部中心 + PCA 开合轴 + 点云跨度宽度）；
   - 属于 `cap_classes`（默认 `test_tube`，当前模型中就是黑色瓶盖）的实例走瓶盖
     专用估计：中心用 2D 分割掩码质心反投影（黑盖深度稀疏时点云中心会被边缘拉偏），
     方向/宽度用顶部 `cap_top_face_ratio`（默认 15%）高度带；最后叠加 base 系
     微调 `cap_grasp_offset_base`（抓太前把 x 调负）；
   - 默认 `use_graspnet=true`：在实例掩码内采样点云送入 GraspNet（聚焦目标）；
   - 另用**全场景点云**做 GraspNet 的碰撞过滤（防止夹爪穿过桌面等未在实例内的表面）；
   - 后处理：碰撞过滤 → NMS → 按分数降序 → 取 `top_k`。
4. 候选筛选 `_select_best`：
   - 分数 ≥ `score_min`，开度 ∈ `[width_min, width_max]`；
   - 计算 `T_base_grasp` 和 `T_base_tcp`；
   - 顶抓（原始倾角 <45°）可选做点云重对中，纠正 GraspNet 只见可见表面导致的偏顶缘；
   - 接近方向相对竖直向下夹角 ≤ `max_tilt_deg`（默认 90°，即允许到水平侧抓，
     禁止从下往上）；
   - 绕接近轴对齐当前腕部 yaw（范围 `yaw_align_max_deg`），减少 IK 限位风险；
   - 工作空间 `ws_box` 检查（TCP 与法兰都检查）；
   - 最低指尖不能穿桌：不够时沿 +Z 抬高，短物体最多抬到 `obj_top +
     max_lift_above_obj_top_m`（默认 2.5cm），使物体仍夹在指垫区；
   - 有效分 = `score - tilt_penalty_weight*(tilt/max_tilt)
     - yaw_penalty_weight*|Δyaw|/π`。
5. 将候选按有效分排序，对前 `ik_check_max` 个做：
   - 目标法兰 IK 可达性检查（默认只用解析解，不跑 scipy 数值兜底）；
   - 视觉候选的 pre-grasp（沿接近轴后退 `approach_dist`）可达性预筛；注意这只用于
     选目标，默认执行端已不再生成 pre-grasp 运动段。
6. 若 GraspNet 全部候选都失败且 `enable_topdown_fallback=true`，执行正上方兜底：
   - 用本实例顶部 30% 点估计中心与水平 PCA 轴；
   - 构造向下 TCP，枚举两个水平主轴 × 两个 180° 方向；
   - 估计开度，执行同样的 workspace/指尖/IK 检查；
   - 状态为 `OK_TOPDOWN`，日志标注 `[topdown_fallback]`。
7. 发布最佳结果、marker、调试图、基座系彩色点云和相机动态 TF；RViz 3D 视图只显示短标签 `GN=<原始GraspNet分>`（兜底显示 `TOP=<兜底分>`），完整物体名/eff/tilt 在 debug_image 和日志中；每个 MarkerArray 先 DELETEALL，防止旧候选文字残留。

### 4.1 为什么全场景碰撞过滤不能省

`ModelFreeCollisionDetector` 检查夹爪开口、两指与接近方向扫掠空间中的场景点数。
如果只用实例点云，桌子、相邻物体都不可见，容易给出朝桌面侧抓的候选。全场景点云
只在 `depth <2m` 内体素降采样后参与碰撞过滤，不影响网络输入仍然是实例点云。

### 4.2 相机 TF

- Orbbec 驱动 `publish_tf=false`；
- `vision_node` 以 30Hz 发布 `base_link → grasp2_camera_color_optical_frame`，
  由 `T_base_flange @ T_flange_cam` 计算；
- URDF 原生帧为 `world → base_link`（Piper URDF 中为恒等固定关节），MoveIt 规划帧为
  `world`；RViz Fixed Frame 为 `base_link`；
- RViz 中彩色点云被视觉节点直接变换到 `base_link` 再发布为
  `/grasp2/scene_cloud_base`（5Hz），因此即使 TF 短暂缺失，RViz 仍显示正确点云。

## 5. IK 求解（`ik_solver.py`）

### 5.1 同源 FK

`fk_matrix(q)` 直接调用 `pyAgxArm.utiles.mdh_kinematics.fk_from_mdh(get_mdh('piper'))`，
并把返回的 xyz + 外旋 xyz 欧拉角转成 4x4 矩阵。这样 IK 验收和真实驱动的
`feedback/tcp_pose` 使用同一套 MDH 参数（实测误差 <0.01mm）。

### 5.2 闭式分支

Piper 是 6-DoF U-R-S 球腕结构：

1. 腕心 `W = p - d6 * R[:,2]` 只由 J1~J3 决定；
2. 肩部有两个方位（正/反肩）；
3. 肩-肘平面二连杆有两个肘分支；
4. 腕部 `M = R3^T R` 有两组翻转（J4/J5/J6）。

最多 8 组分支，闭式求解是微秒级。

### 5.3 限位与择优

- 硬限位：`J1±150°`, `J2[0,180°]`, `J3[-170°,0°]`, `J4±100°`, `J5±70°`, `J6±170°`；
- 软限位：每个方向向内 2°，避免固件拒收贴限位解；
- 每个分支用 `fk_matrix` 反算，要求位置误差 ≤ `ik_pos_tol`、姿态误差 ≤ `ik_ang_tol_deg`；
- 代价：精度 + `near_weight × |q-q_prev|` + 限位裕度小罚 + J4/J6 去扭转小罚；
- 特别地，`near_weight` 使用**不 wrap 的 |q-q_prev|**：Piper 关节是连续区间
  `[-170°,170°]`，不能在 ±180° 处“抄近路”，否则会命令关节穿过限位缺口。
- 闭式无解时，执行端仍可调用 scipy 约束最小二乘多初值兜底；视觉端默认关闭，避免耗时。

## 6. 执行状态机与 MoveIt 规划（`arm_node.py`）

一轮抓取先由 `_build_plan()` 生成有序步骤表，默认 `moveit_direct_grasp=true`：

```text
0. 同步 MoveIt 规划场景（只保留桌面盒，不注入物体盒）
1. 张开夹爪并等待实际宽度接近目标（预测宽度 + margin，不超过 0.1m），确保 MoveIt 规划使用真实的张开夹爪碰撞几何
2. MoveIt 位姿约束直接规划到抓取位姿（MoveIt/KDL IK + OMPL，一次到位）
3. 力限闭合（宽度 0，力 1.5N）
4. MoveIt 位姿约束直接规划抬升 `lift_dist=0.10m`（无 IK 时只缩短抬升目标高度重试）
5. MoveIt 位姿约束直接规划到 place_pose
6. 释放（张开 0.09m）
7. 返回触发前关节位姿（关节目标约束 + OMPL）
```

### 6.1 规划阶段的安全检查

- 目标倾角 ≤ `max_tilt_deg`；
- 放置姿态：`place_keep_grasp_orientation=true` 时保留抓取倾角；`place_lock_yaw=true` 时
  再绕 base Z 将末端 yaw 对齐到 `place_pose` 的 yaw（固定正放，不改变抓取倾角）；
- TCP 与法兰都在 `ws_box`；
- 目标最低指尖不穿桌；
- 默认直达模式下，抓取/抬升/放置的 IK 与碰撞检查全部由 MoveIt 完成；若 MoveIt
  无法求解或规划，整步中止，不执行未经验证的位姿目标；
- MoveIt 模式下实际路径由 MoveIt 做碰撞检查（高精度桌面盒、夹爪/机械臂真实网格）；
  直达模式不注入物体盒，避免抓取位姿自身被粗物体盒判碰撞；
- 旧 `use_moveit=false` 模式仍做解析 IK 与 25 点关节插值 `path_safe` 采样；
- 运动前检查关节反馈新鲜、`arm_status` 无 ERROR、目标年龄 ≤ `target_max_age_s`；
- 非 `plan_only` 真机运动前，如果检测到其它工作空间的 `agx_arm_ctrl_single` 或
  `gripper_node` 进程，拒绝执行（`require_exclusive_can=true`），避免 CAN 多主。

### 6.2 MoveIt 规划与场景

- 默认直达模式通过 `/grasp2/apply_planning_scene` 注入 `grasp2_table`（`world` 帧，
  与 `base_link` 恒等）；URDF 中夹爪手指碰撞网格自动参与，不注入物体盒。
- 抓取/抬升/放置都使用 `/grasp2/move_action` 的位姿约束（`PositionConstraint` +
  `OrientationConstraint`），由 MoveIt 的 KDL IK 与 OMPL `RRTConnect` 直接规划；
  返回起点使用关节约束。`/grasp2/compute_cartesian_path` 只在旧分段模式下使用。
- 抬升默认 `lift_dist=0.10m`：本机 0.12m 在固定抓取姿态下经常没有 IK，MoveIt 会
  等满 `moveit_allowed_planning_time` 才回退，表现为闭爪后停顿约 8 秒；现在默认
  目标可直接求解，规划时间上限也降为 2.5 秒。
- `move_group` 的 `arm_controller` 指向 `moveit_bridge`；bridge 把
  `FollowJointTrajectory` 按 `ctrl_rate=50Hz` 做位置/速度三次 Hermite 重采样后发布
  `/grasp2/control/move_j`；`agx_arm_ctrl` 只在模式切换或空闲后发送一次运动模式帧。
- bridge 默认 `wait_for_convergence=false`：最后一条命令后只排空 0.10s 即返回，
  轨迹末端的真实关节收敛统一由 `arm_node` 的 settle 阶段检查，避免 bridge 和
  arm_node 连续等待两个稳定窗口。轨迹执行看门狗仍保留放宽参数以兼容慢速真机。
- 自动循环默认 `auto_cooldown_s=1.0`（原 5s 造成每轮结束后的明显停滞）；张爪目标
  不低于上一轮释放宽度（0.09m），避免窄物体每轮重复先收拢再张开。
- 有意关闭 octomap/3D 传感器插件：眼在手上相机无法区分自身/夹爪/桌面，碰撞场景由
  执行节点精确注入；启动日志中的 `No 3D sensor plugin(s) defined for octomap updates`
  属于预期提示。
- 直达模式不注入目标物体盒；抓持后也不附加物体碰撞体，简化抓取后的规划。
- 桌面碰撞盒不是薄薄贴在 `table_z_m` 下方 2cm 的粗盒：x 从 0.06m 起覆盖整个
  抓取工作区（避开 `base_link`），顶面 = `table_z_m - table_drop`，默认
  `table_drop=-0.003`，即高于真实桌面 3mm，防止直达 OMPL 路径选到贴桌/穿桌方案。
- 防穿桌/防顶桌使用真实夹爪 STL 碰撞网格的凸包支撑点（`gripper_clearance.py`），
  自动覆盖倾斜姿态下比指尖中心更低的指爪横截面和底座；旧解析公式仅在网格加载
  失败时作为回退（再扣 `finger_low_z_margin_m=10mm`）。
- 直达模式张爪步骤会读取 `/grasp2/feedback/joint_states` 里的 `gripper` 宽度，等到
  与目标开度差 ≤ `gripper_open_confirm_tol_m`（4mm）才开始 MoveIt 位姿规划，避免
  “规划时窄指、执行时宽指”造成的扫桌/穿桌。
- 每段轨迹规划成功后，`arm_node` 用 FK 把关节轨迹转成 TCP 折线，追加发布到
  `/grasp2/planned_path`（`MarkerArray`）；默认直达模式四段均为青色 OMPL，
  旧分段模式的笛卡尔段才用橙色；每轮开始时先 `DELETEALL`，RViz 持续显示本轮路径。

### 6.3 执行阶段

- 50Hz 定时器推进状态机；MoveIt 模式下非阻塞地发送/轮询 action 与服务结果，
  不阻塞回调线程；
- 每步 MoveIt 轨迹下发结束后读取 `/grasp2/feedback/joint_states`，所有关节误差
  < `joint_tol_deg=2°` 且持续 `stable_s=0.25s` 才进入下一步；不再由 bridge 重复等一次；
- 单步超时（`move_timeout_s` 等）、`arm_status` 报 ERROR 或 MoveIt 失败时，取消在飞
  目标并中止本轮，保持当前位置；
- 夹爪命令走 `/grasp2/control/joint_states`；闭爪等待 `gripper_node` 的 HOLDING 确认；
- `dry_run=true` 只打印步骤和关节角，不调用 MoveIt、不发控制消息；
- `plan_only=true` 会调用 MoveIt 完整规划（含场景/位姿 IK/避障），但绝不下发执行；
- `use_moveit=false` 时回退为直接发布 `/grasp2/control/move_j`。

## 7. 夹爪流式控制与零点

- `gripper_node` 订阅 `control/joint_states` 的 `name=['gripper']` 命令；
- 以 200Hz 发 `0x159`：`struct.pack('>iHBB', width_um, force_mN, status, zero)`；
- 闭合时虚拟目标单调推进到 0，跨过部分固件 13~19mm 换向死区；闭合后低力保持；
- 每次断电重启夹爪后必须回零：`scripts/gripper_zero.py`；
- 零点命令应答在 CAN `0x476`（byte0=0x75, byte1=1 表示成功）；夹爪自身状态在
  `0x2A8`（byte6 bit7=homing）。若 `0x476` 成功但 `0x2A8` homing 一直为 0，且
  200Hz 开合命令完全不出力，属于夹爪硬件/接插件链路问题，不是视觉或 IK 的问题。
