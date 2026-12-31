# 真机安全说明

这是用于学习和验证流程的最小抓取 Demo。软件里有保护性检查，但它**不是**经过
安全认证的机器人控制系统。任何时候都以现场人员的判断和硬件急停为准。

## 1. 启动真机前检查清单

- [ ] 机械臂底座、桌面、相机支架紧固，无松动；
- [ ] 工作空间内没有人员的手、头、身体进入机械臂运动范围；
- [ ] 机械臂运动范围无杂物，线缆不会被夹爪/关节勾住；
- [ ] 实体急停按钮在可立即触及的位置，操作者能随时按下；
- [ ] 相机 USB 与机械臂 CAN 线插紧，CAN 接口为 `UP / 1Mbps`；
- [ ] 没有其他工作空间/旧进程同时占用相机或 `can0`；
- [ ] 夹爪已回零且执行过开合自检；如果回零失败或夹爪完全不跟随，禁止下达抓取；
- [ ] 先用安全模式验证视觉目标落在 RViz 中正确位置；
- [ ] 先以 `speed_percent:=10` 运行，确认路径后再考虑提速；
- [ ] 保持 `auto_execute:=false`，只在确认目标后手动 `scripts/grasp.sh`。

## 2. 推荐启动顺序

1. **安全模式**（驱动只读，执行器 `dry_run`）：
   ```bash
   source ~/grasp2_ws/setup.bash
   ros2 launch grasp2_demo demo.launch.py
   ```
   在 RViz 中确认：
   - 机械臂模型姿态与实际一致；
   - 相机点云与真实桌面重合（至少方向、高度一致）；
   - 目标箭头位于物体上方/抓取中心；
   - 触发后 `arm_node` 只打印完整步骤，不发控制命令。

2. 停止安全模式节点（`bash scripts/stop.sh`），确认相机/CAN 已被释放。

3. **真机低速模式**：
   ```bash
   ros2 launch grasp2_demo demo.launch.py allow_motion:=true speed_percent:=10
   ```
   等视觉状态 `OK` 或 `OK_TOPDOWN` 后，一手靠近实体急停，另一手触发：
   ```bash
   bash ~/grasp2_ws/scripts/grasp.sh
   ```

## 3. 软件已做的保护

- 目标新鲜度：目标超过 `target_max_age_s`（默认 5s）拒绝执行；
- 反馈新鲜度：`arm_node` 要求法兰/关节反馈在 1s 内更新；
- 驱动器独占：触发前检查是否有其它工作空间的 `agx_arm_ctrl_single`/`gripper_node`
  （`require_exclusive_can=true`）；
- 起始状态：`arm_status` 为 ERROR 时拒绝；
- 默认直达模式：IK 由 MoveIt/KDL 求解，位姿目标约束默认为位置 3mm、姿态 2°；
  视觉候选预筛仍使用 8mm / 3° 的解析 IK 快速检查；
- 关节软限位：Piper 硬限位内收 2°，并检查全部 6 轴；
- 目标倾角：不允许从下往上穿桌（默认最大 90°）；
- 工作空间盒 `ws_box`：最终 TCP/法兰目标必须在盒内；
- 防穿桌/防顶桌：直接读取夹爪 base、link1、link2 的 STL 碰撞网格凸包，按当前法兰
  姿态和开度计算真实最低点；默认终点还要求高于桌面 5mm；直达模式必须先等张爪实际
  宽度到位（4mm 容差），再让 MoveIt 规划；
- MoveIt 直达规划（默认）：抓取/抬升/放置的位姿 IK 与 OMPL 路径全部交给 MoveIt，
  不再构造 hover/pre-grasp 分段；场景保留高精度桌面盒与夹爪/机械臂真实网格，规划
  失败即中止。桌面盒顶面默认高于 `table_z_m` 3mm（`table_drop=-0.003`），x 从
  0.06m 起以避开底座；`use_moveit=false` 时才使用旧的解析 IK + 25 点 `path_safe` 采样；
- 中间位姿：直达模式没有中间位姿分段；仅当抬升目标不可达时缩短抬升高度重试；
- 单步闭环：所有关节误差 <2° 且持续 0.4s 才进入下一步；
- 超时/错误中止：单步 45s 超时或驱动报告 ERROR 立即停止发新命令，保持当前位置；
- `dry_run`、`plan_only`、`allow_motion`、`auto_execute` 均默认安全侧，不自动使能运动；
  `plan_only=true` 会真实调用 MoveIt 规划，但不下发任何执行/夹爪命令；
- `scripts/preflight.py`、`selftest.py` 都是只读检查，不操作机械臂。

## 4. 软件不能替代的安全措施

- MoveIt 碰撞场景由桌面盒 + 夹爪/机械臂真实网格构成（有意关闭 octomap）；默认直达
  模式不注入目标物体盒，也不是完整环境 3D 重建；遮挡区域、桌下、相邻物体不可见；
  抓持后不把物体作为附着碰撞体；
- GraspNet 的碰撞检查是近似夹爪体积，与 MoveIt 场景盒相互独立；
- 没有力/力矩闭环抓取；夹爪靠设定力和时间判断；
- 相机手眼标定误差可能造成数毫米到厘米级偏差，工作空间应按残差留余量；
- 深度噪声、透明/反光物体、模型误检都可能导致不可预测的接触；
- `std_srvs/Empty` 的 `/grasp2/emergency_stop` 服务是软件级命令，**不是**安全
  等级急停；必须保留实体急停。

## 5. 出现异常时

1. 立即按实体急停，不要等进程超时；
2. 记录 `arm_node`、`vision_node` 日志和 `/grasp2/exec_state`；
3. 断电/重启前先确认人员已远离；
4. 如果 `arm_status` 报错、IK 拒绝或 MoveIt 规划失败，先查原因，不要通过大幅放宽
   `ws_box/path_box`、关闭 `require_exclusive_can` 等方式强行运行；
5. 如果夹爪零点应答 `0x476=7501` 但 `0x2A8` homing 位不置位且开合完全不动，
   按 [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md) 检查手腕航插/驱动板，不要继续下探。

## 6. 调试参数建议

- 先在安全模式下调 `conf_min/score_min/max_tilt_deg/ws_box/table_z_m`；
- 调整 `place_pose` 后用 `scripts/selftest.py` 检查可达性；
- 不要随意关闭 `require_exclusive_can` 或降低/移除 `path_safe`；
- `auto_execute=true` 仅建议在完全隔离的测试台架使用，现场默认保持 false。


## 指尖抓瓶盖补充检查

1. 先确认瓶盖模型的类别名与 `target_classes` 一致，安全模式能看到正确分割掩码；
2. 确认 `grasp_profile:=fingertip` 时日志打印“抓持中心距指尖=4.5mm”，并且
   RViz 中目标坐标原点位于瓶盖中心、接近方向从上方进入；
3. 先用 `target_classes` 只保留瓶盖，避免误抓旁边的红色方块/试管；
4. 首次真机速度保持 `speed_percent:=10`，手放实体急停附近；
5. 瓶盖很矮或桌面高度标定有偏差时，增大 `tip_clearance`（例如 5mm）再做安全模式
   验证；确认指尖不穿桌后才允许运动。
