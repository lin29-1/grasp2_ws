#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Piper 抓取执行节点：视觉目标 → 安全校验 → MoveIt 规划 → 轨迹执行。

默认路径规划模式（use_moveit=true 且 moveit_direct_grasp=true）
==============================================================
* 抓取/抬升以位姿约束直接交给 MoveIt（KDL IK + OMPL RRTConnect）；
* 放置走“放置点正上方悬停（关节目标）→ 竖直笛卡尔下放 → 释放 → 竖直笛卡尔抬起”；
* 规划场景保留高精度桌面盒与机械臂/夹爪真实碰撞网格，不注入目标物体盒；
* ``move_group`` 通过 ``arm_controller/follow_joint_trajectory`` 把轨迹交给
  ``moveit_bridge``，默认以 50Hz Hermite 重采样后的 ``control/move_j`` 关节流
  发送给 agx_arm_ctrl（模式帧只在切换/空闲后发送一次）。

回退模式
========
* ``moveit_direct_grasp=false``：保留旧的分段 hover / pre-grasp / 笛卡尔下探流程；
* ``use_moveit=false``：不启动 MoveIt，使用自研解析 IK + ``control/move_j`` 直接发目标。

一轮动作（默认不自动执行，必须发 /grasp2/trigger）
==================================================
  0. 校验反馈/目标新鲜度、臂状态、工作空间、倾角与指尖高度，并检测重复驱动进程
  1. 张开夹爪（宽度=视觉预测宽度+余量，不超过 0.1m；直达模式等实际宽度到位）
  2. 用 MoveIt 位姿目标直接规划并执行到抓取位姿（IK+OMPL）
  3. 力限闭合夹爪（0 开度 + force，夹到物体即停）
  4. 用 MoveIt 位姿目标抬升（J5 不可达时自动尝试小倾角/更短距离备选）
  5. 移动到放置点正上方悬停位（关节目标）
  6. 沿竖直方向笛卡尔下放到 place_pose
  7. 张开释放
  8. 沿竖直方向笛卡尔抬起，再回到触发前关节位姿（OMPL）

支持非垂直抓取
==============
目标 TCP 的 +Z 就是夹爪接近方向。视觉节点允许到水平侧抓并偏好上方接近；
本节点不假设目标一定“朝下”，而是始终沿着目标自身的接近轴进入，再沿 base +Z
垂直抬起；抓取终点会用真实夹爪 STL 网格检查指尖离桌高度。

安全门控
========
* 运动前检查反馈新鲜、arm_status=OK、目标新鲜、目标在倾角/工作空间范围内；
* 检测到其他工作空间的 agx_arm_ctrl/gripper_node 进程时拒绝真机运动；
* 抓取终点做指尖离桌钳制，中间位姿保持工作空间/指尖高度检查；
* ``dry_run=true`` 只打印完整规划，不调用 MoveIt、不发任何控制消息；
* ``plan_only=true`` 会真实调用 MoveIt 规划（含场景/位姿 IK/避障），但不执行；
* 执行期间持续监控 arm_status，异常或超时立即取消在飞 MoveIt 目标。

话题（节点位于 /grasp2 命名空间）
===============================
订阅:
  /grasp2/tcp_pose                PoseStamped（抓取中心 TCP，base 系）
  /grasp2/grasp_info              Float32MultiArray [score,width,depth,obj_top,obj_bottom,is_graspnet]
  /grasp2/trigger                 std_msgs/Empty（手动触发一次）
  /grasp2/feedback/tcp_pose       PoseStamped（驱动反馈，tcp_offset=0 = 法兰）
  /grasp2/feedback/joint_states   JointState
  /grasp2/feedback/arm_status     DiagnosticArray
  /grasp2/gripper_ctrl_state      String（夹爪状态机）
发布:
  /grasp2/control/move_j          MoveIt 轨迹流（经 moveit_bridge，默认 50Hz）
  /grasp2/control/move_j          旧 IK 模式的 6 关节目标（rad；与 MoveIt 流共用话题）
  /grasp2/control/joint_states    夹爪 name=['gripper']
  /grasp2/exec_state              String（IDLE/RUNNING/DONE/ABORTED:原因）
  /grasp2/planned_path            MarkerArray（规划 TCP 轨迹可视化）
"""
import math
import subprocess
import time

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import Point, Pose, PoseStamped, Vector3
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (
    BoundingVolume,
    CollisionObject,
    Constraints,
    JointConstraint,
    MotionPlanRequest,
    MoveItErrorCodes,
    OrientationConstraint,
    PlanningScene,
    PositionConstraint,
)
from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Empty, Float32MultiArray, String
from visualization_msgs.msg import Marker, MarkerArray

from .gripper_clearance import GripperClearanceModel
from .ik_solver import JHI, JLO, fk_matrix, joint_limit_ok, solve_ik
from .math_utils import (
    approach_tilt_deg,
    flange_from_tcp,
    pose_to_matrix,
    rotation_error,
    rpy_to_matrix,
    tcp_from_flange,
    wrap_angle,
    yaw_of,
)
from .paths import WS

JOINT_NAMES = [f'joint{i}' for i in range(1, 7)]

# diagnostic_msgs 的 OK/ERROR 常量在 rclpy 里是单字节 bytes，内部统一用整数比较。
ARM_LEVEL_OK = 0
ARM_LEVEL_ERROR = 2


def _unique_desc(values):
    """去重并按降序返回正数候选距离（米），用于自适应缩短偏移。"""
    out = []
    for v in values:
        v = float(v)
        if v > 0 and all(abs(v - x) > 1e-6 for x in out):
            out.append(v)
    return out


class ArmNode(Node):
    """Piper 抓取执行节点：接收视觉目标，经安全校验与路径规划后执行抓放流程。"""
    def __init__(self):
        """声明参数、创建订阅/发布/服务客户端，并加载工作空间资产与夹爪净空模型。"""
        super().__init__('arm_node')
        p = self.declare_parameter

        # 话题（相对名 → /grasp2/...）
        p('target_topic', 'tcp_pose')
        p('info_topic', 'grasp_info')
        p('trigger_topic', 'trigger')
        p('flange_feedback_topic', 'feedback/tcp_pose')
        p('joint_feedback_topic', 'feedback/joint_states')
        p('arm_status_topic', 'feedback/arm_status')
        p('exec_state_topic', 'exec_state')

        # 目标与控制
        p('auto_execute', False)          # 默认只手动触发，避免看到物体就动
        p('dry_run', False)               # true=只规划打印，不向驱动发命令
        p('require_exclusive_can', True)  # 拒绝与其他工作空间驱动共存时动臂
        p('auto_cooldown_s', 1.0)
        p('target_max_age_s', 5.0)
        p('feedback_max_age_s', 1.0)

        p('base_frame', 'base_link')
        p('tcp_offset_z_m', 0.125)
        p('finger_tip_offset_m', 0.1425)
        p('finger_half_span_m', 0.05)
        p('finger_low_z_margin_m', 0.010)  # 指尖网格在倾斜姿态下比理论尖点低约 3~9mm，保守扣除
        p('max_tilt_deg', 90.0)

        # 动作序列
        p('go_ready_first', False)
        p('return_to_start', True)
        p('ready_joints_deg', [0.0, 90.0, -70.0, 0.0, 65.0, 0.0])
        p('hover_dist', 0.12)
        p('approach_dist', 0.08)
        p('approach_segments', 1)      # 接近段数；1=从 pre-grasp 一步到抓取位姿
        p('lift_dist', 0.12)               # 抓后抬升高度；竖直姿态不可达时自动带小倾角/缩短
        # place_pose 是 TCP（抓取中心）位姿 [x,y,z,roll,pitch,yaw]，米/度。
        # base 系 (0.30,0,0.10)、pitch=0：夹爪轴竖直向下（倾角 0°）。
        # z=0.10 对应放置面/工作盒垫高约 6cm（指尖比 TCP 低 17.5mm，指尖离桌 8.2cm）；
        # 注意 Piper J5 只有 ±70°：竖直向下可达的最高 TCP z≈0.12m，再高就会被逼出倾角。
        p('place_pose', [0.30, 0.0, 0.04, 180.0, 0.0, 180.0])
        p('place_z_follow_grasp', True)    # true=放置 z 跟随抓取 TCP 高度（放回桌面/同一支撑面）
        p('place_keep_grasp_orientation', False)  # true=放置时保持抓取姿态（不强制转回竖直）；
                                            # 斜抓时强制转竖直会把物体掰歪、放下来就倒
        p('place_lock_yaw', True)           # true=保留抓取倾角，但把末端 yaw 锁定为 place_pose 的 yaw
                                            # （只绕 base Z 转正；false=连 yaw 也沿用抓取姿态）
        p('place_z_clearance_m', 0.003)    # 跟随抓取高度时再抬高的轻放余量（m）
        p('place_hover_dist', 0.08)        # 放置点正上方悬停距离：先到悬停位，再笛卡尔竖直下放

        # 夹爪
        p('gripper_open_margin', 0.01)
        p('gripper_max_width', 0.10)
        p('gripper_close_width', 0.0)
        p('gripper_release_width', 0.09)
        p('gripper_force', 1.5)
        p('gripper_wait_s', 3.0)           # 闭爪“等确认”的上限秒数（不再是固定盲等）
        p('grip_min_wait_s', 0.55)         # 闭爪最短等待：覆盖夹爪 0.3s 力斜坡+采样延迟
        p('exec_rate_hz', 50.0)            # 执行状态机频率
        p('gripper_open_settle_s', 0.10)   # 张爪最短等待；直达模式还会等实际宽度到位
        p('gripper_open_confirm_tol_m', 0.004) # 直达模式等待张爪接近目标的宽度容差
        p('gripper_release_settle_s', 0.70) # 释放后至少等指尖脱离物体（80mm/s × 45mm≈0.6s）
        p('gripper_confirm_abort', False)  # true=闭爪超确认上限即中止本轮
        p('gripper_state_topic', '/grasp2/gripper_ctrl_state')

        # 到位与安全
        p('joint_tol_deg', 2.0)
        p('stable_s', 0.25)
        p('move_timeout_s', 45.0)
        p('ws_box', [0.05, 0.65, -0.50, 0.50, 0.0, 0.65])
        p('path_box', [-0.05, 0.70, -0.60, 0.60, 0.0, 0.70])
        p('table_z_m', 0.0)
        p('tip_clearance_m', 0.005)       # 终点夹爪碰撞网格最低点高于桌面的余量
        p('max_lift_above_obj_top_m', 0.025)  # 短物体防穿桌时的允许上抬量
        p('path_tip_margin_m', 0.0)       # 路径采样的指尖余量，可按现场调大
        p('ik_pos_tol', 0.008)
        p('ik_ang_tol_deg', 3.0)
        p('ik_continuity_max_deg', 120.0)  # 相邻端点关节解最大变化，防止腕部翻支导致路径突变

        # ---- MoveIt 路径规划（默认开启） ----
        p('use_moveit', True)              # true=MoveIt 规划路径；false=旧 IK+move_j 模式
        p('plan_only', False)              # true=真实调用 MoveIt 规划但不执行（需关节反馈）
        p('moveit_base_frame', 'world')      # MoveIt 规划帧（URDF world->base_link 恒等）
        p('moveit_link_name', 'link6')       # MoveIt 姿态/笛卡尔目标 link（SRDF arm 组内）
        p('moveit_move_action', 'move_action')
        p('moveit_execute_action', 'execute_trajectory')
        p('moveit_scene_service', 'apply_planning_scene')
        p('moveit_cartesian_service', 'compute_cartesian_path')
        p('moveit_planner_id', 'RRTConnect')
        p('moveit_num_planning_attempts', 8)
        p('moveit_allowed_planning_time', 2.5)
        p('moveit_velocity_scale', 0.15)
        p('moveit_accel_scale', 0.15)
        p('moveit_direct_grasp', True)     # true=纯 MoveIt 位姿目标 IK+规划，直达抓取，不构造 hover/pre-grasp
        p('moveit_goal_pos_tol_m', 0.003)  # MoveIt 位姿目标位置容差（m），防止贴球面下沿压低
        p('moveit_goal_ang_tol_deg', 2.0)  # MoveIt 位姿目标姿态容差（度）
        p('moveit_use_cartesian', True)
        p('moveit_cart_step', 0.005)       # 笛卡尔 waypoint 位置间距（米）
        p('moveit_cart_fraction_min', 0.95)  # 低于此完成率则回退 OMPL
        p('moveit_cart_timeout_s', 15.0)
        p('moveit_plan_timeout_s', 20.0)
        p('moveit_joint_goal_tol', 0.02)   # 关节目标容差（rad）
        p('moveit_scene_ready_s', 8.0)
        p('table_box_size', [0.70, 1.20, 0.05])  # x 从 0.06m 开始，避开 base_link 底面
        p('table_box_center_x', 0.41)
        p('table_drop', -0.003)            # 负值=盒顶高于 table_z 3mm，给真实接触留安全余量
        p('object_pad_xy', 0.01)
        p('object_top_extra', 0.01)

        # ---- MoveIt 规划路径显示（RViz MarkerArray） ----
        p('show_planned_path', True)
        p('planned_path_topic', 'planned_path')
        p('planned_path_line_width', 0.01)
        p('planned_path_max_points', 2000)   # 单段轨迹最多采样点，防止 marker 过大
        p('planned_path_color', [0.10, 0.85, 1.0, 0.95])            # OMPL：青色
        p('planned_path_cartesian_color', [1.0, 0.60, 0.10, 0.95])  # 笛卡尔：橙色

        g = lambda name: self.get_parameter(name).value
        self.g = g
        self.base_frame = str(g('base_frame'))

        # 与 vision_node 使用同一套指尖接触几何；不一致会导致目标偏移。
        d_tcp = float(g('tcp_offset_z_m'))
        tip = float(g('finger_tip_offset_m'))
        if d_tcp <= 0.0 or d_tcp > tip + 1e-6:
            raise ValueError(
                f'tcp_offset_z_m={d_tcp:.4f} 无效；必须在 (0, finger_tip_offset_m={tip:.4f}] 内')
        self.finger_tip_inset_m = max(0.0, tip - d_tcp)
        try:
            self._gripper_clearance = GripperClearanceModel()
        except Exception as exc:  # noqa: BLE001
            self._gripper_clearance = None
            self.get_logger().warn(
                f'夹爪精确碰撞网格加载失败，防穿桌回退到保守解析模型: {exc!r}')

        # 缓存
        self.T_tcp_target = None
        self.target_mono = None
        self.info = None
        self.T_flange_fb = None
        self.flange_mono = None
        self.joints_fb = None
        self.joints_mono = None
        self.gripper_fb = None
        self.gripper_mono = None
        self.arm_level = ARM_LEVEL_OK
        self.arm_message = ''
        self.state_str = 'IDLE'
        self.busy = False
        self.steps = []
        self.idx = 0
        self.sent = False
        self.t_send = 0.0
        self.stable_t0 = None
        self.next_auto_time = 0.0
        # 夹爪闭环确认：gripper_node 在模式变化时发布
        # CLOSING/OPENING → HOLDING(闭到位或力限夹住) / SETTLE→IDLE(张到位)
        self.g_mode = ''
        self.g_active_dir = None
        self.g_confirmed_dir = None

        # 订阅
        self.create_subscription(PoseStamped, str(g('target_topic')), self.cb_target, 10)
        self.create_subscription(Float32MultiArray, str(g('info_topic')), self.cb_info, 10)
        self.create_subscription(Empty, str(g('trigger_topic')), self.cb_trigger, 10)
        self.create_subscription(PoseStamped, str(g('flange_feedback_topic')), self.cb_flange, 10)
        self.create_subscription(JointState, str(g('joint_feedback_topic')), self.cb_joints, 10)
        self.create_subscription(DiagnosticArray, str(g('arm_status_topic')), self.cb_arm, 10)
        self.create_subscription(String, str(g('gripper_state_topic')),
                                 self.cb_gripper_state, 10)

        # 发布
        self.pub_move_j = self.create_publisher(JointState, 'control/move_j', 10)
        self.pub_gripper = self.create_publisher(JointState, 'control/joint_states', 10)
        self.pub_state = self.create_publisher(
            String, str(g('exec_state_topic')),
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                       reliability=ReliabilityPolicy.RELIABLE))
        self.pub_planned_path = (
            self.create_publisher(MarkerArray, str(g('planned_path_topic')), 10)
            if bool(g('show_planned_path')) else None)
        self._path_markers = []
        self._path_next_id = 0

        self.use_moveit = bool(g('use_moveit'))
        self.plan_only = bool(g('plan_only'))
        self.moveit_base_frame = str(g('moveit_base_frame'))

        # MoveIt 状态（只在 use_moveit=true 时使用）
        self._mi_phase = None
        self._mi_payload = None
        self._mi_label = ''
        self._mi_phase_t0 = 0.0
        self._mi_step_t0 = 0.0
        self._mi_service_future = None
        self._mi_scene_is_sync = True
        self._mi_scene_payload = None
        self._mi_scene_include_obj = True
        self._mi_scene_obj_removed = False
        self._mi_q_start = None
        self._mi_goal_future = None
        self._mi_goal_handle = None
        self._mi_result_future = None
        self._planned_q = None
        self._mi_error_str = {}
        for nm in dir(MoveItErrorCodes):
            val = getattr(MoveItErrorCodes, nm)
            if nm.isupper() and isinstance(val, (int, np.integer)):
                self._mi_error_str.setdefault(int(val), nm)

        if self.use_moveit:
            self.ac_move = ActionClient(
                self, MoveGroup, str(g('moveit_move_action')))
            self.ac_exec = ActionClient(
                self, ExecuteTrajectory, str(g('moveit_execute_action')))
            self.sv_scene = self.create_client(
                ApplyPlanningScene, str(g('moveit_scene_service')))
            self.sv_cart = self.create_client(
                GetCartesianPath, str(g('moveit_cartesian_service')))

        # 50Hz：20Hz 时 stable_s 只有 8 个采样点，确认窗口太粗
        self.create_timer(1.0 / float(g('exec_rate_hz')), self.tick)
        self.set_state('IDLE')
        if self.use_moveit:
            self.get_logger().info(
                f'执行节点就绪（MoveIt 路径规划, IK=MoveIt, '
                f'直达抓取={bool(g("moveit_direct_grasp"))}, '
                f'dry_run={g("dry_run")}, plan_only={g("plan_only")}, '
                f'auto_execute={g("auto_execute")}, '
                f'抓持中心距指尖={self.finger_tip_inset_m * 1000.0:.1f}mm）')
        else:
            self.get_logger().info(
                f'执行节点就绪（旧 IK+move_j 模式, dry_run={g("dry_run")}, '
                f'auto_execute={g("auto_execute")}, '
                f'抓持中心距指尖={self.finger_tip_inset_m * 1000.0:.1f}mm）')

    # ------------------------------------------------------------------
    # 回调和状态
    # ------------------------------------------------------------------
    def cb_target(self, msg: PoseStamped):
        """缓存并校验最新的抓取 TCP 目标（必须位于 base 系）。"""
        try:
            T = pose_to_matrix(msg.pose)
        except ValueError as e:
            self.get_logger().warn(f'忽略非法 tcp_pose: {e}')
            return
        # 目标不是 base 系则拒绝；默认视觉节点发布 base_link。
        if msg.header.frame_id and msg.header.frame_id != self.base_frame:
            self.get_logger().warn(
                f'忽略坐标系不匹配的目标: {msg.header.frame_id} != {self.base_frame}')
            return
        self.T_tcp_target = T
        self.target_mono = time.monotonic()
        self._maybe_auto()

    def cb_info(self, msg: Float32MultiArray):
        """缓存视觉附带的 grasp_info，并尝试自动触发。"""
        self.info = [float(v) for v in msg.data]
        self._maybe_auto()

    def cb_trigger(self, _msg: Empty):
        """响应 /grasp2/trigger 手动触发一轮抓取。"""
        self.try_start('手动触发')

    def cb_flange(self, msg: PoseStamped):
        """缓存驱动反馈的法兰位姿与时间戳。"""
        try:
            self.T_flange_fb = pose_to_matrix(msg.pose)
            self.flange_mono = time.monotonic()
        except ValueError:
            pass

    def cb_joints(self, msg: JointState):
        """把 JointState 解析为按 joint1..joint6 排序的 6 关节向量。"""
        q = [0.0] * 6
        found = 0
        for name, pos in zip(msg.name, msg.position):
            if name.startswith('joint'):
                try:
                    idx = int(name[5:]) - 1
                except ValueError:
                    continue
                if 0 <= idx < 6:
                    q[idx] = float(pos)
                    found += 1
        if found == 6:
            self.joints_fb = np.asarray(q, dtype=np.float64)
            self.joints_mono = time.monotonic()
        if 'gripper' in msg.name:
            idx = msg.name.index('gripper')
            if idx < len(msg.position):
                self.gripper_fb = float(msg.position[idx])
                self.gripper_mono = time.monotonic()

    def cb_arm(self, msg: DiagnosticArray):
        """更新机械臂诊断状态，供运动前/执行中安全门控使用。"""
        if not msg.status:
            return
        # rclpy 中 DiagnosticStatus.level 的 Python 类型在不同版本可能是
        # int，也可能是单字节 bytes（b'\x00'），统一转成整数再比较。
        level = msg.status[0].level
        if isinstance(level, (bytes, bytearray)):
            level = level[0] if len(level) else 0
        self.arm_level = int(level)
        self.arm_message = str(msg.status[0].message)

    def cb_gripper_state(self, msg: String):
        """跟踪夹爪模式，把“命令已执行到位”变成可等待的事件。

        gripper_node 的状态机：CLOSING →(到位或力限触发)→ HOLDING → IDLE，
        OPENING →(到位)→ SETTLE →(0.5s 稳定)→ IDLE。只处理变化沿，因此 200Hz
        重复发布不会带来额外开销。
        """
        raw = str(msg.data or '')
        mode = raw.split()[0] if raw else ''
        prev = self.g_mode
        if mode == prev:
            return
        self.g_mode = mode
        if mode in ('CLOSING', 'OPENING'):
            self.g_active_dir = 'close' if mode == 'CLOSING' else 'open'
            return
        # 终止态：只有方向与本步命令一致才算确认，避免把上一步的收尾当成本步到位。
        if mode in ('HOLDING', 'SETTLE', 'IDLE') and getattr(self, 'g_active_dir', None):
            self.g_confirmed_dir = self.g_active_dir
            self.g_active_dir = None

    def set_state(self, state: str):
        """发布 /grasp2/exec_state 状态字符串。"""
        self.state_str = str(state)
        self.pub_state.publish(String(data=self.state_str))

    def _feedback_fresh(self) -> bool:
        """检查关节（以及旧模式下的法兰）反馈是否在允许时限内。"""
        now = time.monotonic()
        max_age = float(self.g('feedback_max_age_s'))
        joints_ok = (
            self.joints_fb is not None and self.joints_mono is not None
            and now - self.joints_mono < max_age
        )
        if not joints_ok:
            return False
        # MoveIt 规划只依赖 joint_states；旧 IK 模式仍要求法兰反馈。
        if self.use_moveit:
            return True
        return (
            self.T_flange_fb is not None and self.flange_mono is not None
            and now - self.flange_mono < max_age
        )

    def _maybe_auto(self):
        """满足 auto_execute、冷却时间和目标条件时自动开始一轮抓取。"""
        if not bool(self.g('auto_execute')) or self.busy:
            return
        if time.monotonic() < self.next_auto_time:
            return
        if self.T_tcp_target is not None and self.info is not None:
            self.try_start('自动触发')

    # ------------------------------------------------------------------
    # 几何与 IK 安全检查
    # ------------------------------------------------------------------
    def _in_box(self, xyz, key: str) -> bool:
        """判断三维点是否位于参数指定轴对齐盒（ws_box/path_box）内。"""
        b = self.g(key)
        return bool(b[0] <= xyz[0] <= b[1] and b[2] <= xyz[1] <= b[3]
                    and b[4] <= xyz[2] <= b[5])

    def _lowest_tip_z(self, T_flange: np.ndarray) -> float:
        """估算法兰位姿下夹爪最低碰撞点高度（优先真实 STL 网格）。"""
        # 优先用真实夹爪碰撞网格的凸包支撑点，覆盖倾斜时的指爪横截面/底座；
        # 只有网格无法加载时才退回“尖点 - 保守余量”的解析近似。
        if self._gripper_clearance is not None:
            width = float(self.g('gripper_max_width'))
            return float(self._gripper_clearance.lowest_z(T_flange, width))
        p, R = T_flange[:3, 3], T_flange[:3, :3]
        tip = float(self.g('finger_tip_offset_m'))
        half = float(self.g('finger_half_span_m'))
        margin = float(self.g('finger_low_z_margin_m'))
        z = min((p + R @ np.array([0.0, sy, tip]))[2] for sy in (half, -half))
        return float(z - margin)

    def _path_safe(self, q0: np.ndarray, q1: np.ndarray, check_tip=True) -> bool:
        """沿关节线性插值采样 25 点，验证路径盒与指尖高度。"""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        floor = float(self.g('table_z_m')) + float(self.g('path_tip_margin_m'))
        for t in np.linspace(0.0, 1.0, 25):
            T = fk_matrix(q0 + (q1 - q0) * t)
            if not self._in_box(T[:3, 3], 'path_box'):
                return False
            if check_tip and self._lowest_tip_z(T) < floor:
                return False
        return True

    def _solve(self, T_flange: np.ndarray, start: np.ndarray):
        """调用解析优先的 IK 求解器，使用配置中的位置/姿态容差。"""
        return solve_ik(
            T_flange, start,
            pos_tol=float(self.g('ik_pos_tol')),
            ang_tol_deg=float(self.g('ik_ang_tol_deg')),
            near_weight=3.0)

    def _adjust_target_floor(self, T_tcp: np.ndarray, obj_top=None) -> np.ndarray:
        """需要时把 TCP 沿 base +Z 抬高，避免指尖穿桌。"""
        T_tcp = T_tcp.copy()
        T_flange = flange_from_tcp(T_tcp, float(self.g('tcp_offset_z_m')))
        low_z = self._lowest_tip_z(T_flange)
        want = float(self.g('table_z_m')) + float(self.g('tip_clearance_m'))
        need = want - low_z
        if need > 1e-5:
            if obj_top is not None and math.isfinite(float(obj_top)):
                max_lift = max(0.0, float(obj_top) + float(self.g('max_lift_above_obj_top_m')) - float(T_tcp[2, 3]))
                lift = min(need, max_lift)
            else:
                lift = need
            if lift > 1e-5:
                T_tcp[2, 3] += lift
                self.get_logger().warn(
                    f'目标指尖过低，TCP 自动抬高 {lift*1000:.1f}mm 防穿桌')
        return T_tcp

    def _place_tcp_matrix(self, T_grasp_tcp=None) -> np.ndarray:
        """放置位姿（TCP）。place_z_follow_grasp=true 时 z 跟随抓取 TCP 高度。

        物体是从某个支撑面（桌面）抓起来的：抓取时 TCP 高度 = 支撑面 + 抓持点
        高度，所以放回同一支撑面时 TCP 回到同一高度即可，不需要知道物体多高
        （试管抓的是盖，方块抓的是侧/顶，都通用）。再留 place_z_clearance_m 的
        轻放余量；同时不低于“指尖刚好不穿桌”的最低高度。

        place_keep_grasp_orientation=true 时放置沿用抓取时的倾角（不强制转回
        place_pose 的 rpy）：GraspNet 斜抓时若摆放被掰回竖直，物体会跟着歪同样
        角度，落地就倒；保持抓取倾角才能原样放回。

        place_lock_yaw=true 时再把末端 yaw 锁定为 place_pose 的 yaw：只绕 base Z
        旋转当前抓取姿态，保留抓取倾角不变，但让夹爪/物体的水平朝向固定为正放。
        """
        v = [float(x) for x in self.g('place_pose')]
        T = np.eye(4)
        T[:3, :3] = rpy_to_matrix(math.radians(v[3]), math.radians(v[4]), math.radians(v[5]))
        T[:3, 3] = v[:3]
        if T_grasp_tcp is not None and bool(self.g('place_keep_grasp_orientation')):
            R_place = np.asarray(T_grasp_tcp[:3, :3], dtype=np.float64).copy()
            if bool(self.g('place_lock_yaw')):
                # 把当前抓取姿态绕 base +Z 旋转到与 place_pose 的 yaw 一致；
                # 绕竖直轴旋转不会改变抓取倾角（物体仍保持竖直/原倾角）。
                dyaw = wrap_angle(yaw_of(T) - yaw_of(R_place))
                c, s_ = math.cos(dyaw), math.sin(dyaw)
                Rz = np.array([[c, -s_, 0.0],
                               [s_, c, 0.0],
                               [0.0, 0.0, 1.0]], dtype=np.float64)
                R_place = Rz @ R_place
            T[:3, :3] = R_place
        if T_grasp_tcp is not None and bool(self.g('place_z_follow_grasp')):
            inset = float(self.g('finger_tip_offset_m')) - float(self.g('tcp_offset_z_m'))
            floor_z = (float(self.g('table_z_m')) + inset
                       + float(self.g('tip_clearance_m')))
            z = float(T_grasp_tcp[2, 3]) + float(self.g('place_z_clearance_m'))
            T[2, 3] = max(z, floor_z)
        return T

    @staticmethod
    def _waypoint_tilt_variants(R_ref: np.ndarray, p_ref: np.ndarray):
        """生成中间途径点的有界姿态变体（绕水平轴小幅前/后/左/右倾）。

        Piper J5 只有 ±70°，竖直夹爪在高位提升时常先撞到软限位。
        只在抓取完成后的提升等中间段使用该回退；最终抓取姿态绝不被改动。
        返回 (R_variant, tilt_deg, azimuth_deg)，按倾角由小到大排列。
        """
        psi = math.atan2(float(p_ref[1]), float(p_ref[0]))
        out = []
        for deg in (10.0, 20.0, 30.0):
            for off in (0.0, 180.0, 90.0, 270.0):
                ang = psi + math.radians(off)
                axis = np.array([-math.sin(ang), math.cos(ang), 0.0])
                # 绕水平轴旋转；轴同时垂直于目标方位与 base +Z。
                R_var = Rotation.from_rotvec(axis * math.radians(-deg)).as_matrix() @ R_ref
                out.append((R_var, deg, off))
        return out

    def _find_offset_pose(self, T_ref: np.ndarray, axis_base: np.ndarray,
                          distances, prev_q: np.ndarray, label: str,
                          allow_tilt: bool = False):
        """沿固定方向尝试若干偏移距离，返回第一个 IK 可达且路径安全的位姿。

        先严格保持 T_ref 姿态并缩短距离；若仍无解且 allow_tilt=True，
        再在 max_tilt_deg 范围内尝试小幅姿态变体（只用于提升等中间段）。
        """
        axis_base = np.asarray(axis_base, dtype=np.float64)
        axis_base = axis_base / max(1e-12, np.linalg.norm(axis_base))
        d_tcp = float(self.g('tcp_offset_z_m'))
        dists = _unique_desc(distances)

        def try_one(T_try, dist, kind=''):
            """校验候选偏移位姿的工作空间、指尖高度、IK 连续性与路径安全。"""
            # 中间位姿使用更宽的 path_box；最终抓取位姿在 _build_plan 用 ws_box 严检。
            if not self._in_box(T_try[:3, 3], 'path_box'):
                return None
            T_flange = flange_from_tcp(T_try, d_tcp)
            if not self._in_box(T_flange[:3, 3], 'path_box'):
                return None
            if self._lowest_tip_z(T_flange) < float(self.g('table_z_m')) - 0.001:
                return None
            q = solve_ik(
                T_flange, prev_q, pos_tol=float(self.g('ik_pos_tol')),
                ang_tol_deg=float(self.g('ik_ang_tol_deg')), near_weight=3.0,
                allow_numerical=False)   # 候选筛选只用解析 IK，避免数值兜底拖慢规划
            max_jump = math.radians(float(self.g('ik_continuity_max_deg')))
            if q is None or float(np.linalg.norm(q - prev_q)) > max_jump:
                return None
            if not self._path_safe(prev_q, q):
                return None
            if kind:
                self.get_logger().warn(f'{label} 姿态自适应: {kind}')
            return T_try, q, float(dist)

        # 第一轮：姿态严格不变，只缩短偏移距离。
        for dist in dists:
            T = T_ref.copy()
            T[:3, 3] = T[:3, 3] + axis_base * dist
            got = try_one(T, dist)
            if got is not None:
                return got

        # 第二轮：仅中间段允许有界姿态回退，解决 J5 限位导致的“提升不可达”。
        if allow_tilt:
            max_tilt = float(self.g('max_tilt_deg')) + 0.5
            for R_var, deg, off in self._waypoint_tilt_variants(T_ref[:3, :3], T_ref[:3, 3]):
                for dist in dists:
                    T = T_ref.copy()
                    T[:3, :3] = R_var
                    T[:3, 3] = T[:3, 3] + axis_base * dist
                    if approach_tilt_deg(T) > max_tilt:
                        continue
                    got = try_one(T, dist, f'倾 {deg:.0f}° @ {off:.0f}° 距离 {dist:.2f}m')
                    if got is not None:
                        return got
        return None, None, None

    def _other_workspace_drivers(self):
        """找出其他工作空间的 Piper 驱动/夹爪进程（只读取进程表，不发信号）。"""
        own = str(WS)
        hits = []
        for pattern in ('agx_arm_ctrl_single', 'gripper_node'):
            try:
                r = subprocess.run(
                    ['pgrep', '-af', pattern], capture_output=True, text=True, timeout=1.0)
            except Exception:
                continue
            for line in r.stdout.splitlines():
                if 'pgrep' in line or own in line:
                    continue
                hits.append(line.strip())
        return hits

    # ------------------------------------------------------------------
    # 生成一串完整动作，只有规划全部成功才开始下发第一条命令
    # ------------------------------------------------------------------
    def _move_step(self, q, label, pose=None, cartesian_from=None,
                   cartesian=False, remove_object_before=False):
        """构造关节目标步骤；legacy 模式只用 q，MoveIt 还带位姿/笛卡尔元数据。"""
        return ('move', {
            'q': np.asarray(q, dtype=np.float64),
            'pose': None if pose is None else np.asarray(pose, dtype=np.float64),
            'pose_goal': False,
            'cartesian_from': (None if cartesian_from is None
                               else np.asarray(cartesian_from, dtype=np.float64)),
            'cartesian': bool(cartesian),
            'remove_object_before': bool(remove_object_before),
        }, label)

    def _pose_step(self, pose, label, remove_object_before=False):
        """MoveIt 位姿目标步骤：IK 与路径全部由 MoveIt 完成，不做解析 IK。"""
        return ('move', {
            'q': None,
            'pose': np.asarray(pose, dtype=np.float64),
            'pose_goal': True,
            'cartesian_from': None,
            'cartesian': False,
            'remove_object_before': bool(remove_object_before),
        }, label)

    def _pick_pose_alternatives(self, T_ref: np.ndarray, dists, q_prev):
        """沿 base +Z 抬升的候选位姿（先原姿态、再小倾角；距离由大到小）。

        Piper J5 只有 ±70°：竖直抓取后想抬得更高，抬升段必须允许一点倾角
        （否则高位竖直姿态无 IK）。这里只用于抓取后的中间抬升，**不改变**
        抓取姿态和放置姿态。若给了 q_prev（抓取点估计关节解），用解析 IK
        先筛一遍，避免把不可达候选丢给 MoveIt 逐个试错浪费时间。
        """
        g = self.g
        d_tcp = float(g('tcp_offset_z_m'))
        max_tilt = float(g('max_tilt_deg')) + 0.5
        alts = []
        seen = set()

        def add(T_alt, note):
            """过滤并记录一个抬升位姿备选：路径盒、指尖高度、IK 连续性和路径安全。"""
            if not self._in_box(T_alt[:3, 3], 'path_box'):
                return
            Tf = flange_from_tcp(T_alt, d_tcp)
            if not self._in_box(Tf[:3, 3], 'path_box'):
                return
            if self._lowest_tip_z(Tf) < float(g('table_z_m')) - 0.001:
                return
            if approach_tilt_deg(T_alt) > max_tilt:
                return
            if q_prev is not None and solve_ik(
                    Tf, q_prev, pos_tol=float(g('ik_pos_tol')),
                    ang_tol_deg=float(g('ik_ang_tol_deg')), near_weight=3.0,
                    allow_numerical=False) is None:
                return
            key = np.round(np.concatenate(
                [Tf[:3, :3].ravel(), Tf[:3, 3]]) / 0.004).astype(np.int64).tobytes()
            if key in seen:
                return
            seen.add(key)
            alts.append((Tf, note))

        tilt_variants = self._waypoint_tilt_variants(T_ref[:3, :3], T_ref[:3, 3])
        # 高度优先：同一距离先试原姿态，再试 10/20/30° 小倾角；再试更短的
        # 距离（避免为了“竖直”反而只抬 5cm）。
        for d_alt in dists:
            T_alt = T_ref.copy()
            T_alt[2, 3] += d_alt
            add(T_alt, f'原姿态 抬升 {d_alt:.2f}m')
            for R_var, deg, off in tilt_variants:
                T_alt = T_ref.copy()
                T_alt[:3, :3] = R_var
                T_alt[2, 3] += d_alt
                add(T_alt, f'倾 {deg:.0f}°@{off:.0f}° 抬升 {d_alt:.2f}m')
        return alts

    def _build_direct_moveit_plan(self, T_tcp: np.ndarray, T_flange_target: np.ndarray,
                                  width: float, q_cur: np.ndarray, obj_top):
        """纯 MoveIt 直达方案：IK 与路径规划全部交给 MoveIt，不再构造中间位姿。"""
        g = self.g
        d_tcp = float(g('tcp_offset_z_m'))
        steps = []

        table_z = float(g('table_z_m'))
        obj_top_est = float(obj_top) if obj_top is not None else float(T_tcp[2, 3])
        obj_h = max(0.02, obj_top_est - table_z + float(g('object_top_extra')))
        # 直达模式不需要用物体盒绕行；场景同步只保留桌面，并在同一 diff 中
        # 清掉可能残留的旧物体盒，随后直接把位姿目标交给 MoveIt。
        steps.append((
            'scene',
            (float(T_tcp[0, 3]), float(T_tcp[1, 3]), float(width), float(obj_h), False),
            '同步 MoveIt 规划场景（桌面）'))

        if bool(g('go_ready_first')):
            q_ready = np.radians(np.asarray(g('ready_joints_deg'), dtype=np.float64))
            if not joint_limit_ok(q_ready):
                return None, 'ready_joints_deg 超出软限位'
            steps.append(self._move_step(q_ready, '回待命位姿'))

        # 上一轮释放宽度已设为 gripper_release_width；本步至少保持到该宽度，
        # 避免窄物体在每轮循环开始时还额外收拢/张开一次。需要更宽时再开到目标值。
        max_w = float(g('gripper_max_width'))
        w_open = min(max(float(g('gripper_release_width')),
                         min(float(width) + float(g('gripper_open_margin')), max_w)),
                     max_w)
        steps.append(('grip', (w_open, float(g('gripper_force')),
                              {'min_wait': float(g('gripper_open_settle_s')),
                               'require_confirm': True,
                               'confirm_mode': 'width',
                               'dir': 'open'}),
                      f'张开夹爪 {w_open:.3f}m'))

        # 直接从当前位姿规划到抓取位姿：MoveIt 用位姿约束自行求解 IK，
        # 不再生成 hover / pre-grasp / 分段下探。物体盒在规划前移除。
        steps.append(self._pose_step(
            T_flange_target, 'MoveIt 直接规划到抓取位姿',
            remove_object_before=True))

        steps.append(('grip', (float(g('gripper_close_width')), float(g('gripper_force')),
                              {'min_wait': float(g('grip_min_wait_s')),
                               'require_confirm': True, 'dir': 'close'}),
                      '闭合力限抓取'))

        # 抓取点关节解（仅用于抬升候选的快速 IK 预筛，不用于执行）
        q_grasp_est = None
        if q_cur is not None:
            try:
                q_grasp_est = self._solve(T_flange_target, q_cur)
            except Exception:  # noqa: BLE001
                q_grasp_est = None

        lift_d = float(g('lift_dist'))
        T_lift = T_tcp.copy()
        T_lift[2, 3] += lift_d
        if (not self._in_box(T_lift[:3, 3], 'path_box')
                or not self._in_box(flange_from_tcp(T_lift, d_tcp)[:3, 3], 'path_box')):
            return None, '抬升位姿超出路径盒'
        # 先原姿态按距离由大到小，再带小倾角（J5 限位：竖直姿态抬不高）。
        lift_cands = self._pick_pose_alternatives(
            T_tcp, _unique_desc([lift_d, 0.10, 0.08, 0.05]), q_grasp_est)
        if not lift_cands:
            return None, '抬升位姿无可达解'
        lift_cands = lift_cands[:13]          # 备选太多会让 MoveIt 逐个试错变慢
        T_first, note_first = lift_cands[0]
        lift_step = self._pose_step(T_first, f'MoveIt 规划抬升（{note_first}）')
        if len(lift_cands) > 1:
            lift_step[1]['pose_alternatives'] = lift_cands[1:]
        steps.append(lift_step)

        T_place = self._place_tcp_matrix(T_tcp)
        if not self._in_box(T_place[:3, 3], 'ws_box'):
            return None, 'place_pose 超出工作空间盒'
        T_place_flange = flange_from_tcp(T_place, d_tcp)

        # 放置：先到放置点正上方 place_hover_dist 悬停，再沿竖直方向笛卡尔下放到
        # place_pose，释放后再竖直抬起。竖直悬停位在 z 稍高处会碰到 J5 限位，
        # 因此悬停姿态允许自动带一点最小可行倾角，下放过程中姿态会转回竖直
        # （TCP 仍走一条竖直直线）。
        hover_d = float(g('place_hover_dist'))
        hover_pose = None
        q_place = q_hover = None
        if hover_d > 1e-6 and q_cur is not None:
            q_seed = q_grasp_est if q_grasp_est is not None else q_cur
            q_place = self._solve(T_place_flange, q_seed)
            if q_place is not None:
                Th, qh, _ = self._find_offset_pose(
                    T_place, np.array([0.0, 0.0, 1.0]), [hover_d],
                    q_place, '放置点上方悬停', allow_tilt=True)
                if Th is not None and qh is not None:
                    hover_pose = (Th, qh)
        if hover_pose is not None:
            T_hover_tcp, q_hover = hover_pose
            T_hover_flange = flange_from_tcp(T_hover_tcp, d_tcp)
            steps.append(self._move_step(
                q_hover, f'移动到放置点上方 {hover_d:.2f}m（悬停）',
                pose=T_hover_flange, cartesian=False))
            steps.append(self._move_step(
                q_place, '沿竖直方向下放到放置位姿',
                pose=T_place_flange, cartesian_from=T_hover_flange,
                cartesian=True))
        else:
            if hover_d > 1e-6:
                self.get_logger().warn('放置悬停位姿不可达，退回 MoveIt 直接位姿目标')
            steps.append(self._pose_step(T_place_flange, 'MoveIt 直接规划到放置位姿'))

        steps.append(('grip', (float(g('gripper_release_width')), 1.0,
                              {'min_wait': float(g('gripper_release_settle_s')),
                               'require_confirm': False}),
                      '释放物体'))

        if hover_pose is not None:
            # 释放后先沿竖直方向抬回悬停位，再回触发前位姿（避免贴桌/贴盒横移）。
            steps.append(self._move_step(
                q_hover, '释放后沿竖直方向抬起',
                pose=T_hover_flange, cartesian_from=T_place_flange,
                cartesian=True))

        if bool(g('return_to_start')):
            q_final = np.clip(q_cur, JLO, JHI)
            final_label = '返回触发前位姿(限位钳制)'
            if np.max(np.abs(q_final - q_cur)) > 1e-6:
                self.get_logger().warn(
                    '触发前关节反馈略超软限位，返回目标已钳制到安全范围')
        else:
            q_final = np.radians(np.asarray(g('ready_joints_deg'), dtype=np.float64))
            final_label = '回待命位姿'
        if not joint_limit_ok(q_final):
            return None, '返回目标超出软限位'
        steps.append(self._move_step(q_final, final_label))
        return steps, None

    def _build_plan(self, T_tcp_target: np.ndarray, width: float):
        """根据目标与宽度生成完整动作步骤表；默认交给纯 MoveIt 直达规划。"""
        g = self.g
        d_tcp = float(g('tcp_offset_z_m'))
        # 正常执行必须有反馈；dry_run 无反馈时从固定待命关节开始做离线规划。
        if self.joints_fb is not None:
            q_cur = np.asarray(self.joints_fb, dtype=np.float64).copy()
        else:
            q_cur = np.radians(np.asarray(g('ready_joints_deg'), dtype=np.float64))

        info = self.info or []
        obj_top = info[3] if len(info) >= 4 and math.isfinite(info[3]) else None
        T_tcp = self._adjust_target_floor(T_tcp_target, obj_top)

        tilt = approach_tilt_deg(T_tcp)
        if tilt > float(g('max_tilt_deg')) + 0.5:
            return None, f'目标倾角 {tilt:.1f}° > max_tilt_deg={g("max_tilt_deg")}'
        if not self._in_box(T_tcp[:3, 3], 'ws_box'):
            return None, '目标 TCP 超出工作空间盒'

        T_flange_target = flange_from_tcp(T_tcp, d_tcp)
        if not self._in_box(T_flange_target[:3, 3], 'ws_box'):
            return None, '目标法兰超出工作空间盒'
        low_z = self._lowest_tip_z(T_flange_target)
        if low_z < float(g('table_z_m')) - 0.002:
            return None, f'目标指尖低于桌面 {low_z:.3f}m，拒绝执行'

        # 默认纯 MoveIt 方案：不调用解析 IK，不做 hover/pre-grasp 分段，
        # 直接以位姿目标交给 MoveIt 完成 IK + 路径规划。
        if self.use_moveit and bool(g('moveit_direct_grasp')):
            return self._build_direct_moveit_plan(
                T_tcp, T_flange_target, width, q_cur, obj_top)

        steps = []

        # 0) MoveIt 规划场景：桌面碰撞盒常驻；物体盒在粗移动阶段参与避碰，
        #    到抓取下探前由执行状态机移除，以便手指贴合物体。
        table_z = float(g('table_z_m'))
        obj_top_est = float(obj_top) if obj_top is not None else float(T_tcp[2, 3])
        obj_h = max(0.02, obj_top_est - table_z + float(g('object_top_extra')))
        steps.append((
            'scene',
            (float(T_tcp[0, 3]), float(T_tcp[1, 3]), float(width), float(obj_h)),
            '同步 MoveIt 规划场景（桌面+物体）'))

        q_seed = q_cur

        # 可选：先回固定待命位姿，适合现场每次从任意姿态开始的场景。
        if bool(g('go_ready_first')):
            q_ready = np.radians(np.asarray(g('ready_joints_deg'), dtype=np.float64))
            if not joint_limit_ok(q_ready):
                return None, 'ready_joints_deg 超出软限位'
            if (not self.use_moveit) and not self._path_safe(q_cur, q_ready):
                return None, '当前位姿→待命位姿 路径不安全'
            steps.append(self._move_step(q_ready, '回待命位姿'))
            q_seed = q_ready

        # 1) 先固定抓取位姿的 IK 分支，再沿接近轴反推 pre-grasp 和 hover。
        #    MoveIt 的笛卡尔下探要求 start/goal 在同一个腕部连续分支；若按
        #    hover→pre→grasp 正向逐点取“离上一点最近”的解，pre-grasp 可能落到
        #    正腕分支，而 grasp 只有反腕分支可达，导致笛卡尔只能走 17%~59% 后
        #    突然回退 OMPL 翻腕。反向构造可保证 hover/pre/grasp 同一分支。
        approach_axis = T_tcp[:3, 2].copy()
        q_grasp = self._solve(T_flange_target, q_seed)
        if q_grasp is None:
            return None, '抓取位姿无可达 IK'

        T_pre, q_pre, pre_d = self._find_offset_pose(
            T_tcp, -approach_axis,
            [g('approach_dist'), 0.06, 0.04, 0.02], q_grasp, 'pre-grasp')
        if T_pre is None:
            return None, 'pre-grasp 位姿无可达连续 IK'
        if abs(pre_d - float(g('approach_dist'))) > 1e-6:
            self.get_logger().warn(f'接近距离自适应: {g("approach_dist")}→{pre_d:.2f}m')

        T_hover, q_hover, hover_d = self._find_offset_pose(
            T_tcp, np.array([0.0, 0.0, 1.0]),
            [g('hover_dist'), 0.10, 0.08, 0.05], q_pre, 'hover')
        T_hover_flange = (None if T_hover is None
                          else flange_from_tcp(T_hover, d_tcp))
        if T_hover is None:
            self.get_logger().warn(
                '抓取点上方无同分支连续 IK，跳过 hover，直接在当前高度进入 pre-grasp')
            if (not self.use_moveit) and not self._path_safe(q_cur, q_pre):
                return None, '当前位姿→pre-grasp 路径不安全'
        elif (not self.use_moveit) and not self._path_safe(q_cur, q_hover):
            return None, '当前位姿→hover 路径不安全'

        w_open = min(float(width) + float(g('gripper_open_margin')),
                     float(g('gripper_max_width')))
        # 张爪默认不阻塞：夹爪物理全行程约 3.5s，远慢于臂运动，但紧接着的 hover
        # 移动就有约 3s，两者天然并行，这里只需等命令被 gripper_node 接管。
        # 例外：hover 不可达被跳过时，张爪到闭爪之间只剩约 1.9s，冷启动会来不及
        # 张到目标宽度 → 改成等真正到位，宁可慢也不松。
        steps.append(('grip', (w_open, float(g('gripper_force')),
                              {'min_wait': float(g('gripper_open_settle_s')),
                               'require_confirm': T_hover is None,
                               'dir': 'open'}),
                      f'张开夹爪 {w_open:.3f}m'))

        if T_hover is not None:
            if abs(hover_d - float(g('hover_dist'))) > 1e-6:
                self.get_logger().warn(f'hover 距离自适应: {g("hover_dist")}→{hover_d:.2f}m')
            steps.append(self._move_step(
                q_hover, f'移动到抓取点上方 {hover_d:.2f}m',
                pose=T_hover_flange, cartesian=False))
            q_seed = q_hover

        # 3) 沿目标自身的接近轴后退到 pre-grasp（端点与 grasp 同分支）
        T_pre_flange = flange_from_tcp(T_pre, d_tcp)
        steps.append(self._move_step(
            q_pre, f'移动到接近起点（沿接近轴后退 {pre_d:.2f}m）',
            pose=T_pre_flange, cartesian=False))
        q_seed = q_pre

        # 4) pre-grasp -> grasp：优先交给 MoveIt 笛卡尔直线下探；
        #    legacy 模式仍按关节插值一次 move_j 到抓取位姿。
        p_pre, p_target = T_pre[:3, 3], T_tcp[:3, 3]
        n_seg = max(1, int(g('approach_segments')))
        T_prev_flange = T_pre_flange
        for i in range(1, n_seg + 1):
            s_i = i / n_seg
            Ti = T_tcp.copy()
            Ti[:3, 3] = p_pre + (p_target - p_pre) * s_i
            Tfi = flange_from_tcp(Ti, d_tcp)
            qi = q_grasp.copy() if i == n_seg else self._solve(Tfi, q_seed)
            if qi is None:
                return None, f'接近段 {i}/{n_seg} IK 失败'
            if float(np.linalg.norm(qi - q_seed)) > math.radians(
                    float(g('ik_continuity_max_deg'))):
                return None, f'接近段 {i}/{n_seg} 跨 IK 分支，拒绝执行'
            if (not self.use_moveit) and not self._path_safe(q_seed, qi):
                return None, f'接近段 {i}/{n_seg} 路径检查失败'
            label = ('沿接近轴下探到抓取位姿' if n_seg == 1
                     else f'沿接近轴下探 {i}/{n_seg}')
            steps.append(self._move_step(
                qi, label, pose=Tfi, cartesian_from=T_prev_flange,
                cartesian=True, remove_object_before=(i == 1)))
            T_prev_flange = Tfi
            q_seed = qi

        q_grasp = q_seed
        T_grasp_flange = T_prev_flange

        # 5) 闭爪：0 开度 + 力限，夹到物体即停
        # 闭爪必须真正确认夹住再抬：等 gripper_node 报 HOLDING（到位/力限触发），
        # 上限 gripper_wait_s；min_wait 给力斜坡留时间，避免读到上一条命令的收尾状态。
        steps.append(('grip', (float(g('gripper_close_width')), float(g('gripper_force')),
                              {'min_wait': float(g('grip_min_wait_s')),
                               'require_confirm': True, 'dir': 'close'}),
                      '闭合力限抓取'))

        # 6) 垂直抬起（base +Z），兼容非垂直抓取且避免沿物体方向拖拽
        T_lift, q_lift, lift_d = self._find_offset_pose(
            T_tcp, np.array([0.0, 0.0, 1.0]),
            [g('lift_dist'), 0.10, 0.08, 0.05], q_grasp, 'lift',
            allow_tilt=True)
        if T_lift is None:
            return None, '抓取后提升位姿无可达 IK'
        if abs(lift_d - float(g('lift_dist'))) > 1e-6:
            self.get_logger().warn(f'提升距离自适应: {g("lift_dist")}→{lift_d:.2f}m')
        T_lift_flange = flange_from_tcp(T_lift, d_tcp)
        steps.append(self._move_step(
            q_lift, f'垂直抬起 {lift_d:.2f}m',
            pose=T_lift_flange, cartesian_from=T_grasp_flange, cartesian=True))
        q_seed = q_lift

        # 7) 移动到抓取后的放置/展示位姿
        T_place = self._place_tcp_matrix(T_tcp)
        if not self._in_box(T_place[:3, 3], 'ws_box'):
            return None, 'place_pose 超出工作空间盒'
        T_place_flange = flange_from_tcp(T_place, d_tcp)
        q_place = self._solve(T_place_flange, q_seed)
        if q_place is None:
            return None, 'place_pose 无可达 IK'
        if (not self.use_moveit) and not self._path_safe(q_seed, q_place):
            return None, 'place_pose 路径不安全'
        steps.append(self._move_step(
            q_place, '移动到放置位姿', pose=T_place_flange, cartesian=False))
        q_seed = q_place

        # 8) 释放
        # 释放不阻塞整段行程，但要等指尖确实脱离物体（实测夹爪 80mm/s，
        # 从 ~45mm 张到 90mm 约 0.6s）；其余行程与后续“返回位姿”2.8s 天然并行。
        steps.append(('grip', (float(g('gripper_release_width')), 1.0,
                              {'min_wait': float(g('gripper_release_settle_s')),
                               'require_confirm': False}),
                      '释放物体'))

        # 9) 回到触发前位姿（或固定待命）。
        #    实测机械臂刚上电时某关节反馈可能比理论 0 位多 0.1~0.3°；
        #    若直接原样作为目标会在发送时被软限位拒绝。这里先钳制到 JLO/JHI，
        #    既保留“回到起始附近”的意图，又保证任何下发目标都在合法范围内。
        if bool(g('return_to_start')):
            q_final = np.clip(q_cur, JLO, JHI)
            final_label = '返回触发前位姿(限位钳制)'
            if np.max(np.abs(q_final - q_cur)) > 1e-6:
                self.get_logger().warn('触发前关节反馈略超软限位，返回目标已钳制到安全范围')
        else:
            q_final = np.radians(np.asarray(g('ready_joints_deg'), dtype=np.float64))
            final_label = '回待命位姿'
        if self.use_moveit or self._path_safe(q_seed, q_final):
            steps.append(self._move_step(q_final, final_label))
        else:
            self.get_logger().warn('返回路径不安全，流程将在放置位姿结束')

        # 规划阶段一次性验收所有关节目标：绝不在执行到一半才发现超限。
        for kind, payload, label in steps:
            if kind == 'move':
                q = payload.get('q') if isinstance(payload, dict) else payload
                if q is not None and not joint_limit_ok(q):
                    return None, f'规划步骤超出软限位: {label}'
        return steps, None

    # ------------------------------------------------------------------
    # 规划路径可视化（RViz MarkerArray；显示 TCP 轨迹）
    # ------------------------------------------------------------------
    def _planned_color(self, cartesian: bool):
        """读取 OMPL 或笛卡尔路径的 RGBA 颜色参数并保证长度为 4。"""
        key = ('planned_path_cartesian_color' if cartesian
               else 'planned_path_color')
        c = list(self.g(key))
        if len(c) < 4:
            c = (c + [1.0, 1.0, 1.0, 1.0])[:4]
        return [float(v) for v in c[:4]]

    def _clear_planned_path(self):
        """清空并删除 RViz 中的规划路径 Marker。"""
        self._path_markers = []
        self._path_next_id = 0
        if self.pub_planned_path is None:
            return
        ma = MarkerArray()
        m = Marker()
        m.header.frame_id = self.base_frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.orientation.w = 1.0
        m.ns = 'planned_path'
        m.id = 0
        m.action = Marker.DELETEALL
        ma.markers = [m]
        self.pub_planned_path.publish(ma)

    def _publish_planned_trajectory(self, joint_traj, label: str,
                                    cartesian: bool = False):
        """把 MoveIt 关节轨迹用 FK 转成 TCP 折线并追加到 /grasp2/planned_path。"""
        if self.pub_planned_path is None or joint_traj is None:
            return
        pts_joints = getattr(joint_traj, 'points', None)
        names = list(getattr(joint_traj, 'joint_names', []))
        if not pts_joints or not all(n in names for n in JOINT_NAMES):
            return
        idx = [names.index(n) for n in JOINT_NAMES]
        d_tcp = float(self.g('tcp_offset_z_m'))
        pts = []
        for jp in pts_joints:
            pos = getattr(jp, 'positions', [])
            if len(pos) <= max(idx):
                continue
            q = [float(pos[i]) for i in idx]
            T_tcp = tcp_from_flange(fk_matrix(q), d_tcp)
            p = T_tcp[:3, 3]
            pts.append((float(p[0]), float(p[1]), float(p[2])))
        if not pts:
            return

        max_pts = max(10, int(self.g('planned_path_max_points')))
        if len(pts) > max_pts:
            step = int(math.ceil(len(pts) / max_pts))
            sampled = pts[::step]
            if sampled[-1] != pts[-1]:
                sampled.append(pts[-1])
            pts = sampled

        m = Marker()
        m.header.frame_id = self.base_frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.orientation.w = 1.0
        m.ns = 'planned_path'
        m.id = self._path_next_id
        self._path_next_id += 1
        m.type = Marker.LINE_STRIP
        m.action = Marker.ADD
        m.scale.x = float(self.g('planned_path_line_width'))
        r, g_, b, a = self._planned_color(cartesian)
        m.color.r, m.color.g, m.color.b, m.color.a = r, g_, b, a
        m.points = []
        for x, y, z in pts:
            pt = Point()
            pt.x, pt.y, pt.z = x, y, z
            m.points.append(pt)
        self._path_markers.append(m)
        # 重发当前轮全部段，避免 volatile 话题丢帧导致旧段消失。
        ma = MarkerArray()
        ma.markers = list(self._path_markers)
        self.pub_planned_path.publish(ma)

    # ------------------------------------------------------------------
    # MoveIt 规划场景 / 轨迹规划 / 执行
    # ------------------------------------------------------------------
    def _mi_error(self, code) -> str:
        """把 MoveItErrorCodes 枚举值翻译成可读文本。"""
        return self._mi_error_str.get(int(code), str(code))

    @staticmethod
    def _mi_pose_msg(T: np.ndarray) -> Pose:
        """矩阵 -> geometry_msgs/Pose（waypoints 必须是 Pose，不能是 PoseStamped）。"""
        ps = Pose()
        ps.position.x, ps.position.y, ps.position.z = (float(v) for v in T[:3, 3])
        q = Rotation.from_matrix(T[:3, :3]).as_quat()
        ps.orientation.x = float(q[0])
        ps.orientation.y = float(q[1])
        ps.orientation.z = float(q[2])
        ps.orientation.w = float(q[3])
        return ps

    @staticmethod
    def _mi_box(oid: str, frame_id: str, x: float, y: float, z: float,
                dx: float, dy: float, dz: float, op: int) -> CollisionObject:
        """构造一个轴对齐碰撞盒 CollisionObject（含独立 primitive_poses）。"""
        co = CollisionObject()
        co.id = oid
        co.header.frame_id = frame_id
        p1 = Pose()
        p1.position.x, p1.position.y, p1.position.z = float(x), float(y), float(z)
        p1.orientation.w = 1.0
        co.pose = p1
        pr = SolidPrimitive()
        pr.type = SolidPrimitive.BOX
        pr.dimensions = [float(dx), float(dy), float(dz)]
        co.primitives = [pr]
        # primitive_poses 必须是独立 Pose 实例；共享同一对象会触发 rosidl 断言。
        p2 = Pose()
        p2.position.x, p2.position.y, p2.position.z = float(x), float(y), float(z)
        p2.orientation.w = 1.0
        co.primitive_poses = [p2]
        # 注意：Jazzy 下 CollisionObject.operation 在服务序列化路径中要求 bytes。
        co.operation = op
        return co

    def _mi_scene_objects(self, sync_payload=None, remove_obj=False,
                          include_obj=True):
        """组装 MoveIt 规划场景中的桌面盒与可选物体盒碰撞对象。"""
        objs = []
        if remove_obj:
            co = CollisionObject()
            co.id = 'grasp2_obj'
            co.operation = CollisionObject.REMOVE
            objs.append(co)
            return objs

        tz = float(self.g('table_z_m'))
        tb = [float(v) for v in self.g('table_box_size')]
        drop = float(self.g('table_drop'))
        objs.append(self._mi_box(
            'grasp2_table', self.moveit_base_frame,
            float(self.g('table_box_center_x')), 0.0,
            tz - drop - tb[2] / 2.0,
            tb[0], tb[1], tb[2], CollisionObject.ADD))
        if sync_payload is not None:
            if include_obj:
                x, y, w, h = [float(v) for v in sync_payload[:4]]
                pad = float(self.g('object_pad_xy'))
                side = max(w, 0.02) + pad
                objs.append(self._mi_box(
                    'grasp2_obj', self.moveit_base_frame,
                    x, y, tz + h / 2.0,
                    side, side, max(h, 0.01), CollisionObject.ADD))
            # 直达模式不向场景添加物体盒，也不对不存在的 id 发 REMOVE；
            # 否则 ApplyPlanningScene 会因为“对象不存在”返回失败。
        return objs

    def _mi_start_scene(self, sync_payload=None, is_sync=True, include_obj=True):
        """向 move_group 异步发送 ApplyPlanningScene 服务请求。"""
        self._mi_scene_payload = sync_payload
        self._mi_scene_is_sync = bool(is_sync)
        self._mi_scene_include_obj = bool(include_obj)
        self._mi_service_future = None
        self._mi_phase = 'scene_wait'
        self._mi_phase_t0 = time.monotonic()

    def _mi_tick_scene(self, label: str):
        """推进规划场景同步状态机：等待服务就绪、处理响应并进入下一步。"""
        now = time.monotonic()
        if self._mi_phase == 'scene_wait':
            if not self.sv_scene.service_is_ready():
                if now - self._mi_phase_t0 > float(self.g('moveit_scene_ready_s')):
                    self.abort(f'{label}: /apply_planning_scene 服务不可用或超时')
                return
            objs = self._mi_scene_objects(
                self._mi_scene_payload, remove_obj=not self._mi_scene_is_sync,
                include_obj=self._mi_scene_include_obj)
            sc = PlanningScene()
            sc.is_diff = True
            sc.world.collision_objects = objs
            req = ApplyPlanningScene.Request()
            req.scene = sc
            self._mi_service_future = self.sv_scene.call_async(req)
            self._mi_phase = 'scene_call'
            self._mi_phase_t0 = now
            return

        if self._mi_phase == 'scene_call':
            fut = self._mi_service_future
            if fut is None or not fut.done():
                if now - self._mi_phase_t0 > 5.0:
                    self.abort(f'{label}: apply_planning_scene 超时')
                return
            try:
                ok = bool(fut.result().success)
            except Exception as exc:  # noqa: BLE001
                self.abort(f'{label}: apply_planning_scene 失败 {exc!r}')
                return
            if not ok:
                self.abort(f'{label}: apply_planning_scene 被拒绝')
                return
            if self._mi_scene_is_sync:
                self._mi_scene_obj_removed = not self._mi_scene_include_obj
                if self._mi_scene_include_obj:
                    self.get_logger().info('  ✓ MoveIt 规划场景已同步（桌面+物体）')
                else:
                    self.get_logger().info(
                        '  ✓ MoveIt 规划场景已同步（桌面；物体盒已移除）')
                self.next_step()
            else:
                self._mi_scene_obj_removed = True
                if self._mi_payload is not None and self._mi_payload.get('pose_goal'):
                    self.get_logger().info('  ✓ 已移除物体碰撞盒，开始 MoveIt 位姿规划')
                else:
                    self.get_logger().info('  ✓ 已移除物体碰撞盒，开始贴物下探')
                self._mi_begin_move_plan()
            return

        if self._mi_phase == 'immediate':
            self.next_step()

    def _mi_q_for_plan(self) -> np.ndarray:
        """返回本次 MoveIt 规划的起始关节角（真实反馈或 plan_only 模拟值）。"""
        if self.plan_only and self._planned_q is not None:
            return self._planned_q.copy()
        if self.joints_fb is not None:
            return np.asarray(self.joints_fb, dtype=np.float64).copy()
        raise RuntimeError('缺少关节反馈，无法生成 MoveIt 起始状态')

    def _mi_start_move(self, payload):
        """初始化 MoveIt 移动步骤状态；必要时先移除物体碰撞盒。"""
        now = time.monotonic()
        self._mi_payload = payload
        self._mi_phase_t0 = now
        self._mi_step_t0 = now
        self._mi_goal_future = None
        self._mi_goal_handle = None
        self._mi_result_future = None
        self._mi_goal_q = None
        self._mi_pose_try_idx = 0
        try:
            self._mi_q_start = self._mi_q_for_plan()
        except RuntimeError as exc:
            self.abort(str(exc))
            return
        if payload.get('remove_object_before') and not self._mi_scene_obj_removed:
            self._mi_start_scene(sync_payload=None, is_sync=False)
        else:
            self._mi_begin_move_plan()

    def _mi_build_cart_req(self, T_from: np.ndarray, T_to: np.ndarray):
        """构造笛卡尔直线路径请求，按步长细分为位姿航点。"""
        req = GetCartesianPath.Request()
        req.header.frame_id = self.moveit_base_frame
        req.group_name = 'arm'
        req.link_name = str(self.g('moveit_link_name'))
        js = JointState()
        js.name = list(JOINT_NAMES)
        js.position = [float(v) for v in self._mi_q_start]
        req.start_state.joint_state = js

        p0, p1 = T_from[:3, 3], T_to[:3, 3]
        dist = float(np.linalg.norm(p1 - p0))
        step = max(1e-4, float(self.g('moveit_cart_step')))
        n = max(2, int(math.ceil(dist / step)) + 1)
        R0 = Rotation.from_matrix(T_from[:3, :3])
        R1 = Rotation.from_matrix(T_to[:3, :3])
        rv = (R0.inv() * R1).as_rotvec()
        req.waypoints = []
        for i in range(1, n + 1):
            a = i / n
            Ti = np.eye(4)
            Ti[:3, 3] = p0 + (p1 - p0) * a
            Ti[:3, :3] = (R0 * Rotation.from_rotvec(rv * a)).as_matrix()
            req.waypoints.append(self._mi_pose_msg(Ti))
        req.max_step = max(0.01, step * 2.0)
        req.jump_threshold = 0.0
        req.avoid_collisions = True
        req.max_velocity_scaling_factor = min(
            1.0, max(0.05, float(self.g('moveit_velocity_scale')) * 1.5))
        req.max_acceleration_scaling_factor = float(self.g('moveit_accel_scale'))
        return req

    def _mi_build_req_base(self):
        """构造关节/位姿规划请求的公共部分。"""
        req = MotionPlanRequest()
        req.group_name = 'arm'
        req.pipeline_id = 'ompl'
        req.planner_id = str(self.g('moveit_planner_id'))
        req.allowed_planning_time = float(self.g('moveit_allowed_planning_time'))
        req.num_planning_attempts = int(self.g('moveit_num_planning_attempts'))
        req.max_velocity_scaling_factor = float(self.g('moveit_velocity_scale'))
        req.max_acceleration_scaling_factor = float(self.g('moveit_accel_scale'))
        ws = req.workspace_parameters
        ws.header.frame_id = self.moveit_base_frame
        ws.min_corner.x = ws.min_corner.y = ws.min_corner.z = -1.5
        ws.max_corner.x = ws.max_corner.y = ws.max_corner.z = 1.5

        # 显式规划起点：真实执行取最新关节反馈；plan_only 取模拟推进状态。
        js = JointState()
        js.name = list(JOINT_NAMES)
        js.position = [float(v) for v in self._mi_q_start]
        req.start_state.joint_state = js
        return req

    def _mi_build_pose_req(self, T_goal: np.ndarray):
        """位姿目标约束：由 MoveIt/KDL 完成 IK，不再使用本项目的解析 IK。"""
        req = self._mi_build_req_base()
        link = str(self.g('moveit_link_name'))
        pos_tol = max(0.001, float(self.g('moveit_goal_pos_tol_m')))
        ang_tol = math.radians(max(0.5, float(self.g('moveit_goal_ang_tol_deg'))))

        pc = PositionConstraint()
        pc.header.frame_id = self.moveit_base_frame
        pc.link_name = link
        pc.target_point_offset = Vector3()
        pc.weight = 1.0

        sphere = SolidPrimitive()
        sphere.type = SolidPrimitive.SPHERE
        sphere.dimensions = [pos_tol]
        bv = BoundingVolume()
        bv.primitives = [sphere]
        bv.primitive_poses = [self._mi_pose_msg(T_goal)]
        pc.constraint_region = bv

        oc = OrientationConstraint()
        oc.header.frame_id = self.moveit_base_frame
        oc.link_name = link
        q = Rotation.from_matrix(T_goal[:3, :3]).as_quat()
        oc.orientation.x = float(q[0])
        oc.orientation.y = float(q[1])
        oc.orientation.z = float(q[2])
        oc.orientation.w = float(q[3])
        oc.absolute_x_axis_tolerance = ang_tol
        oc.absolute_y_axis_tolerance = ang_tol
        oc.absolute_z_axis_tolerance = ang_tol
        oc.parameterization = OrientationConstraint.ROTATION_VECTOR
        oc.weight = 1.0

        c = Constraints()
        c.position_constraints = [pc]
        c.orientation_constraints = [oc]
        req.goal_constraints = [c]
        return req

    def _mi_build_joint_req(self):
        """构造关节目标 OMPL 规划请求。"""
        req = self._mi_build_req_base()
        tol = float(self.g('moveit_joint_goal_tol'))
        q_goal = np.asarray(self._mi_payload['q'], dtype=np.float64)
        c = Constraints()
        c.joint_constraints = [
            JointConstraint(joint_name=n, position=float(q),
                            above_tolerance=tol, below_tolerance=tol,
                            weight=1.0)
            for n, q in zip(JOINT_NAMES, q_goal)
        ]
        req.goal_constraints = [c]
        return req

    def _mi_start_ompl(self):
        """发起 MoveGroup 规划请求（位姿或关节约束，plan_only=true 模式）。"""
        goal = MoveGroup.Goal()
        payload = self._mi_payload
        # 笛卡尔步骤（q=None，只有 pose）失败回退时也按位姿目标重规划；
        # 若带了 q（旧分段模式）仍按关节目标回退。
        use_pose = bool(payload.get('pose_goal')) or (
            payload.get('pose') is not None and payload.get('q') is None)
        if use_pose:
            idx = int(getattr(self, '_mi_pose_try_idx', 0))
            if idx > 0:
                alts = payload.get('pose_alternatives') or []
                T_pose, note = alts[idx - 1]
                self.get_logger().warn(f'  改用位姿备选#{idx}: {note}')
            else:
                T_pose = np.asarray(payload['pose'], dtype=np.float64)
            goal.request = self._mi_build_pose_req(T_pose)
        else:
            goal.request = self._mi_build_joint_req()
        # MoveGroup 只负责规划；真实执行统一显式走 ExecuteTrajectory，
        # 避免 combined plan+execute 隐式重置起点/自动重规划。
        goal.planning_options.plan_only = True
        goal.planning_options.look_around = False
        goal.planning_options.replan = False
        self._mi_goal_obj = goal
        self._mi_goal_future = None
        self._mi_goal_handle = None
        self._mi_result_future = None
        self._mi_phase = 'ompl_wait'
        self._mi_phase_t0 = time.monotonic()

    def _mi_start_execute(self, robot_traj):
        """把规划出的 RobotTrajectory 交给 ExecuteTrajectory 动作执行。"""
        self._mi_goal_q = self._mi_traj_last_q(robot_traj.joint_trajectory)
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = robot_traj
        goal.controller_names = ['arm_controller']
        self._mi_goal_obj = goal
        self._mi_goal_future = None
        self._mi_goal_handle = None
        self._mi_result_future = None
        self._mi_phase = 'exec_wait'
        self._mi_phase_t0 = time.monotonic()

    def _mi_begin_move_plan(self):
        """根据步骤类型选择笛卡尔路径或 OMPL 规划。"""
        payload = self._mi_payload
        use_cart = (
            not bool(payload.get('pose_goal'))
            and bool(self.g('moveit_use_cartesian'))
            and bool(payload.get('cartesian'))
            and payload.get('pose') is not None
            and payload.get('cartesian_from') is not None
        )
        if use_cart:
            self._mi_phase = 'cart_wait'
            self._mi_phase_t0 = time.monotonic()
        else:
            self._mi_start_ompl()

    @staticmethod
    def _mi_traj_last_q(traj):
        """取轨迹最后一个点的 6 关节位置作为期望收敛目标。"""
        if traj is None or not traj.points:
            return None
        names = list(traj.joint_names)
        if not all(n in names for n in JOINT_NAMES):
            return None
        pos = traj.points[-1].positions
        if len(pos) < len(names):
            return None
        return np.array(
            [pos[names.index(n)] for n in JOINT_NAMES], dtype=np.float64)

    def _mi_update_planned_q(self, traj, q_fallback=None):
        """plan_only 模式下用规划轨迹末态推进模拟起始关节角。"""
        last = self._mi_traj_last_q(traj)
        if last is None and q_fallback is not None:
            last = np.asarray(q_fallback, dtype=np.float64)
        if last is not None:
            self._planned_q = last

    def _mi_clear_action_state(self):
        """清除 MoveGroup/ExecuteTrajectory 的动作句柄与结果 future。"""
        self._mi_goal_future = None
        self._mi_goal_handle = None
        self._mi_result_future = None

    def _mi_cancel_inflight(self):
        """取消正在进行的 MoveIt 目标并清理动作状态。"""
        gh = self._mi_goal_handle
        fut = self._mi_goal_future
        if gh is None and fut is not None and fut.done():
            try:
                gh = fut.result()
            except Exception:
                gh = None
        self._mi_clear_action_state()
        if gh is not None:
            try:
                gh.cancel_goal_async()
            except Exception:
                pass
        self._mi_phase = None
        self._mi_service_future = None

    def _mi_phase_timeout(self, phase: str) -> float:
        """返回各 MoveIt 状态机阶段的超时阈值（秒）。"""
        if phase.startswith('cart'):
            return float(self.g('moveit_cart_timeout_s'))
        if phase in ('scene_wait', 'scene_call'):
            return float(self.g('moveit_scene_ready_s')) + 5.0
        if phase.startswith('exec') or phase == 'settle':
            return float(self.g('move_timeout_s'))
        return float(self.g('moveit_plan_timeout_s'))

    def _mi_tick_move(self, payload, label: str, now: float):
        """推进 MoveIt 规划/执行/稳定收敛状态机，处理回退、超时与异常。"""
        if not self.plan_only and self.arm_level >= ARM_LEVEL_ERROR:
            self.abort(f'{label}: 臂状态异常 {self.arm_message}')
            return
        if self._mi_phase is None:
            self.abort(f'{label}: MoveIt 状态机未初始化')
            return

        if self._mi_phase in ('scene_wait', 'scene_call'):
            self._mi_tick_scene(label)
            return

        total_limit = (float(self.g('moveit_plan_timeout_s')) + 15.0
                       if self.plan_only
                       else float(self.g('move_timeout_s')) + 15.0)
        if now - self._mi_step_t0 > total_limit:
            self.abort(f'{label}: 步骤总超时({total_limit:.0f}s)')
            return
        pt = self._mi_phase_timeout(self._mi_phase)
        if now - self._mi_phase_t0 > pt:
            self.abort(f'{label}: {self._mi_phase} 阶段超时({pt:.0f}s)')
            return

        phase = self._mi_phase

        if phase == 'cart_wait':
            if not self.sv_cart.service_is_ready():
                return
            # 关键：以实际关节反馈的 FK 作为笛卡尔起点。上一步是按关节容差
            # 收敛的，实际法兰位姿与解析 IK 目标可能差几毫米/几度；若仍用
            # 理论 T_pre 作为起点，compute_cartesian_path 常在首个 waypoint
            # 就失败（fraction=0.17~0.59）并回退 OMPL，臂看起来突然冲过去。
            T_from_plan = np.asarray(payload['cartesian_from'], dtype=np.float64)
            T_from_actual = fk_matrix(self._mi_q_start)
            p_err = float(np.linalg.norm(T_from_actual[:3, 3] - T_from_plan[:3, 3]))
            r_err = float(rotation_error(T_from_actual[:3, :3], T_from_plan[:3, :3]))
            if p_err > 0.003 or r_err > math.radians(1.0):
                self.get_logger().debug(
                    f'  笛卡尔起点按实际反馈修正: Δp={p_err * 1000.0:.1f}mm '
                    f'Δθ={math.degrees(r_err):.1f}°')
            T_to = np.asarray(payload['pose'], dtype=np.float64)
            req = self._mi_build_cart_req(T_from_actual, T_to)
            self._mi_service_future = self.sv_cart.call_async(req)
            self._mi_phase = 'cart_call'
            self._mi_phase_t0 = now
            return

        if phase == 'cart_call':
            fut = self._mi_service_future
            if fut is None or not fut.done():
                return
            try:
                r = fut.result()
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warn(f'  {label}: 笛卡尔服务异常 {exc!r} → 回退 OMPL')
                self._mi_start_ompl()
                return
            frac = float(r.fraction)
            npts = len(r.solution.joint_trajectory.points)
            self.get_logger().info(
                f'  笛卡尔规划: fraction={frac:.2f} 点={npts} '
                f'err={self._mi_error(r.error_code.val)}')
            if frac < float(self.g('moveit_cart_fraction_min')) or npts == 0:
                self.get_logger().warn(f'  {label}: 笛卡尔完成率不足 → 回退 OMPL')
                self._mi_start_ompl()
                return
            self._publish_planned_trajectory(
                r.solution.joint_trajectory, label, cartesian=True)
            if self.plan_only:
                self._mi_update_planned_q(
                    r.solution.joint_trajectory, payload['q'])
                self.get_logger().info(f'  ✓ (plan_only) {label}: 笛卡尔规划通过')
                self._mi_cancel_inflight()
                self.next_step()
                return
            self._mi_start_execute(r.solution)
            return

        if phase == 'ompl_wait':
            if not self.ac_move.server_is_ready():
                return
            self._mi_goal_future = self.ac_move.send_goal_async(self._mi_goal_obj)
            self._mi_phase = 'ompl_goal'
            self._mi_phase_t0 = now
            return

        if phase == 'ompl_goal':
            fut = self._mi_goal_future
            if fut is None or not fut.done():
                return
            try:
                gh = fut.result()
            except Exception as exc:  # noqa: BLE001
                self.abort(f'{label}: MoveGroup send_goal 异常 {exc!r}')
                return
            if gh is None or not gh.accepted:
                self.abort(f'{label}: MoveGroup 目标被拒绝')
                return
            self._mi_goal_handle = gh
            self._mi_result_future = gh.get_result_async()
            self._mi_phase = 'ompl_result'
            self._mi_phase_t0 = now
            return

        if phase == 'ompl_result':
            fut = self._mi_result_future
            if fut is None or not fut.done():
                return
            try:
                wrapped = fut.result()
            except Exception as exc:  # noqa: BLE001
                self.abort(f'{label}: MoveGroup 结果异常 {exc!r}')
                return
            if wrapped is None:
                self.abort(f'{label}: MoveGroup 无结果')
                return
            code = int(wrapped.result.error_code.val)
            if code != int(MoveItErrorCodes.SUCCESS):
                alts = payload.get('pose_alternatives') or []
                is_pose_goal = bool(payload.get('pose_goal')) or (
                    payload.get('pose') is not None and payload.get('q') is None)
                if (is_pose_goal
                        and int(getattr(self, '_mi_pose_try_idx', 0)) < len(alts)):
                    self._mi_pose_try_idx = int(
                        getattr(self, '_mi_pose_try_idx', 0)) + 1
                    self._mi_clear_action_state()
                    self._mi_start_ompl()
                    return
                kind = '位姿规划' if is_pose_goal else '关节规划'
                self.abort(f'{label}: MoveIt {kind}失败 {self._mi_error(code)}')
                return
            self._publish_planned_trajectory(
                wrapped.result.planned_trajectory.joint_trajectory,
                label, cartesian=False)
            if self.plan_only:
                self._mi_update_planned_q(
                    wrapped.result.planned_trajectory.joint_trajectory,
                    payload.get('q'))
                kind = '位姿目标(IK+OMPL)' if payload.get('pose_goal') else '关节目标(OMPL)'
                self.get_logger().info(f'  ✓ (plan_only) {label}: {kind} 规划通过')
                self._mi_clear_action_state()
                self._mi_phase = None
                self.next_step()
                return
            # 规划成功 → 显式交给 ExecuteTrajectory 执行（与笛卡尔段走同一执行链）
            self._mi_start_execute(wrapped.result.planned_trajectory)
            return

        if phase == 'exec_wait':
            if not self.ac_exec.server_is_ready():
                return
            self._mi_goal_future = self.ac_exec.send_goal_async(self._mi_goal_obj)
            self._mi_phase = 'exec_goal'
            self._mi_phase_t0 = now
            return

        if phase == 'exec_goal':
            fut = self._mi_goal_future
            if fut is None or not fut.done():
                return
            try:
                gh = fut.result()
            except Exception as exc:  # noqa: BLE001
                self.abort(f'{label}: ExecuteTrajectory send_goal 异常 {exc!r}')
                return
            if gh is None or not gh.accepted:
                self.abort(f'{label}: ExecuteTrajectory 目标被拒绝')
                return
            self._mi_goal_handle = gh
            self._mi_result_future = gh.get_result_async()
            self._mi_phase = 'exec_result'
            self._mi_phase_t0 = now
            return

        if phase == 'exec_result':
            fut = self._mi_result_future
            if fut is None or not fut.done():
                return
            try:
                wrapped = fut.result()
            except Exception as exc:  # noqa: BLE001
                self.abort(f'{label}: ExecuteTrajectory 结果异常 {exc!r}')
                return
            if wrapped is None:
                self.abort(f'{label}: ExecuteTrajectory 无结果')
                return
            code = int(wrapped.result.error_code.val)
            if code != int(MoveItErrorCodes.SUCCESS):
                self.abort(f'{label}: 轨迹执行失败 {self._mi_error(code)}')
                return
            self._mi_clear_action_state()
            self._mi_phase = 'settle'
            self._mi_phase_t0 = now
            self.stable_t0 = None
            return

        if phase == 'settle':
            q_goal = getattr(self, '_mi_goal_q', None)
            if q_goal is None and payload.get('q') is not None:
                q_goal = payload['q']
            if q_goal is not None and self.converged(q_goal):
                if self.stable_t0 is None:
                    self.stable_t0 = now
                elif now - self.stable_t0 >= float(self.g('stable_s')):
                    self.get_logger().info(f'  ✓ {label} 到位(MoveIt)')
                    self._mi_phase = None
                    self.next_step()
            else:
                self.stable_t0 = None
            return

        if phase == 'immediate':
            self._mi_phase = None
            self.next_step()

    # ------------------------------------------------------------------
    # 启动与执行
    # ------------------------------------------------------------------
    def try_start(self, why: str):
        """执行全部运动前安全门控，生成计划并启动一轮抓取。"""
        if self.busy:
            self.get_logger().warn('执行中，忽略本次触发')
            return
        dry_run = bool(self.g('dry_run'))
        plan_only = bool(self.g('plan_only'))
        if not dry_run:
            if not self._feedback_fresh():
                self.get_logger().warn('无新鲜的臂反馈(joint_states)，拒绝执行')
                return
            if self.arm_level >= ARM_LEVEL_ERROR:
                self.get_logger().warn(f'臂状态异常: {self.arm_message}，拒绝执行')
                return
            # plan_only 不执行任何运动，不需要独占 CAN 的进程检查。
            if (not plan_only) and bool(self.g('require_exclusive_can')):
                others = self._other_workspace_drivers()
                if others:
                    self.get_logger().error(
                        '检测到其他工作空间的 Piper 驱动/夹爪进程，拒绝真机运动：\n  '
                        + '\n  '.join(others[:5])
                        + '\n请先停止旧工作空间节点，再重新触发。')
                    self.set_state('ABORTED:multiple_drivers')
                    return

        if self.T_tcp_target is None or self.info is None:
            self.get_logger().warn('尚无有效抓取目标/grasp_info，拒绝执行')
            return
        age = time.monotonic() - (self.target_mono or 0.0)
        if age > float(self.g('target_max_age_s')):
            self.get_logger().warn(f'目标已过期({age:.1f}s)，拒绝执行')
            return
        if len(self.info) < 2:
            self.get_logger().warn('grasp_info 数据不足，拒绝执行')
            return
        width = max(0.0, float(self.info[1]))
        # 宽度异常时仍可凭力限闭合，但给出明显提示。
        if width > float(self.g('gripper_max_width')):
            self.get_logger().warn(
                f'视觉目标宽度 {width:.3f}m 超过夹爪最大开度 '
                f'{float(self.g("gripper_max_width")):.3f}m，按最大张开')

        # MoveIt plan_only 模式下用反馈姿态模拟后续规划起点；真实执行时以反馈为准。
        self._planned_q = (None if self.joints_fb is None
                           else np.asarray(self.joints_fb, dtype=np.float64).copy())
        self._mi_scene_obj_removed = False
        self._mi_phase = None
        self._clear_planned_path()

        steps, error = self._build_plan(self.T_tcp_target.copy(), width)
        if error is not None:
            self.get_logger().warn(f'规划失败: {error}')
            self.set_state('ABORTED:' + error)
            return

        self.steps = steps
        self.idx = 0
        self.sent = False
        self.stable_t0 = None
        self._reset_gripper_events()
        self.busy = True
        self.set_state('RUNNING')
        if self.use_moveit:
            mode = ('MoveIt直达(IK=MoveIt)' if self.g('moveit_direct_grasp')
                    else 'MoveIt分段')
        else:
            mode = 'IK+move_j'
        self.get_logger().info(
            f'=== 开始抓取({why}) [{mode}]，共 {len(steps)} 步，'
            f'目标宽度={width:.3f}m dry_run={dry_run} plan_only={plan_only} ===')

    def _tick_grip(self, payload, label: str, now: float):
        """推进夹爪步骤：等待方向确认/实际宽度到位或最短稳定时间。"""
        opts = payload[2] if len(payload) > 2 else {}
        waited = now - self.t_send
        min_wait = float(opts.get('min_wait', 0.0))
        if opts.get('require_confirm'):
            # 关键步：闭爪等状态机方向确认；直达模式张爪还必须等实际宽度接近目标，
            # 这样随后 MoveIt 规划看到的是“已张开”的夹爪碰撞几何，避免规划用窄指
            # 而执行时宽指继续展开扫到桌面。
            if waited < min_wait:
                return
            if opts.get('confirm_mode') == 'width':
                if self.plan_only or bool(self.g('dry_run')):
                    reached = self.g_confirmed_dir == opts.get('dir')
                else:
                    fb = self.gripper_fb
                    age = (time.monotonic() - (self.gripper_mono or 0.0))
                    tol = float(self.g('gripper_open_confirm_tol_m'))
                    reached = (
                        fb is not None
                        and age < float(self.g('feedback_max_age_s'))
                        and abs(fb - float(payload[0])) <= tol)
            else:
                reached = self.g_confirmed_dir == opts.get('dir')
            if reached:
                self.get_logger().info(
                    f'  ✓ {label}（夹爪已确认，{waited:.2f}s）')
                self.next_step()
                return
            if waited >= float(self.g('gripper_wait_s')):
                if bool(self.g('gripper_confirm_abort')):
                    self.abort(f'{label}：{waited:.1f}s 内未收到夹爪到位确认')
                else:
                    self.get_logger().warn(
                        f'  ？ {label}：仍未收到夹爪确认，按上限 {waited:.1f}s 继续')
                    self.next_step()
            return
        # 非阻塞步（张爪/释放）：只等命令被接管，物理行程与后续臂运动并行
        if waited >= min_wait:
            self.next_step()

    def tick(self):
        """50Hz 执行状态机主循环：发送当前步骤并检查到位/超时/臂状态。"""
        if not self.busy:
            return
        dry_run = bool(self.g('dry_run'))
        if not dry_run and self.arm_level >= ARM_LEVEL_ERROR:
            self.abort(f'臂状态异常: {self.arm_message}')
            return
        if self.idx >= len(self.steps):
            self.next_step()
            return

        kind, payload, label = self.steps[self.idx]
        now = time.monotonic()
        if not self.sent:
            self.send(kind, payload, label)
            # send 可能因内部规划超限直接 abort；此时不要再置 sent。
            if not self.busy:
                return
            self.sent = True
            self.t_send = now
            self.stable_t0 = None
            return

        if kind == 'grip':
            self._tick_grip(payload, label, now)
            return

        if kind == 'scene':
            if not self.use_moveit or dry_run:
                self.next_step()
            else:
                self._mi_tick_scene(label)
            return

        # kind == 'move'
        q_target = payload.get('q') if isinstance(payload, dict) else payload
        if self.use_moveit and not dry_run:
            self._mi_tick_move(payload, label, now)
            return

        # 旧 IK + move_j 模式（或 dry_run 模拟）
        if self.converged(q_target):
            if self.stable_t0 is None:
                self.stable_t0 = now
            elif now - self.stable_t0 >= float(self.g('stable_s')):
                self.get_logger().info(f'  ✓ {label} 到位')
                self.next_step()
        else:
            self.stable_t0 = None
            if now - self.t_send > float(self.g('move_timeout_s')):
                self.abort(f'{label} 超时({self.g("move_timeout_s"):.0f}s)')

    def send(self, kind: str, payload, label: str):
        """下发单步命令（夹爪、场景同步、MoveIt 轨迹或旧模式 move_j）。"""
        self.get_logger().info(f'[{self.idx + 1}/{len(self.steps)}] {label}')
        dry_run = bool(self.g('dry_run'))

        if kind == 'grip':
            width, force = float(payload[0]), float(payload[1])
            if dry_run or self.plan_only:
                tag = 'dry_run' if dry_run else 'plan_only'
                self.get_logger().info(
                    f'  ({tag}) gripper width={width:.3f}m force={force:.1f}N')
                # 无运动/无硬件时直接视为本步已完成，否则会白等确认上限。
                self.g_confirmed_dir = 'close' if width < 0.05 else 'open'
                return
            msg = JointState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.name = ['gripper']
            msg.position = [width]
            msg.effort = [force]
            self.pub_gripper.publish(msg)
            return

        if kind == 'scene':
            if dry_run:
                self.get_logger().info('  (dry_run) 跳过 MoveIt 规划场景同步')
                return
            if self.use_moveit:
                include_obj = True
                scene_payload = payload
                if isinstance(payload, tuple) and len(payload) >= 5:
                    scene_payload = payload[:4]
                    include_obj = bool(payload[4])
                self._mi_start_scene(scene_payload, is_sync=True,
                                     include_obj=include_obj)
            return

        # kind == 'move'
        q = payload.get('q') if isinstance(payload, dict) else payload
        if q is not None:
            q = np.asarray(q, dtype=np.float64)
            if not joint_limit_ok(q):
                self.abort('内部规划生成了超软限位的关节目标')
                return

        if dry_run:
            if isinstance(payload, dict) and payload.get('pose_goal'):
                T = np.asarray(payload['pose'], dtype=np.float64)
                self.get_logger().info(
                    f'  (dry_run) MoveIt 位姿目标 xyz={np.round(T[:3, 3], 3).tolist()} '
                    '(IK+OMPL)')
            elif (isinstance(payload, dict) and payload.get('cartesian')
                    and payload.get('pose') is not None):
                T0 = payload.get('cartesian_from')
                T1 = np.asarray(payload['pose'], dtype=np.float64)
                p0 = None if T0 is None else np.round(np.asarray(T0)[:3, 3], 3).tolist()
                self.get_logger().info(
                    f'  (dry_run) MoveIt 笛卡尔路径 {p0} -> '
                    f'{np.round(T1[:3, 3], 3).tolist()}')
            elif q is not None:
                deg = np.degrees(q)
                if self.use_moveit and isinstance(payload, dict) and payload.get('cartesian'):
                    self.get_logger().info(
                        f'  (dry_run) MoveIt cartesian deg={np.round(deg, 1).tolist()}')
                elif self.use_moveit:
                    self.get_logger().info(
                        f'  (dry_run) MoveIt OMPL deg={np.round(deg, 1).tolist()}')
                else:
                    self.get_logger().info(
                        f'  (dry_run) move_j deg={np.round(deg, 1).tolist()}')
            return

        if self.use_moveit:
            self._mi_start_move(payload if isinstance(payload, dict) else {'q': q})
            return

        if self.plan_only:
            self.get_logger().info(
                f'  (plan_only) legacy move_j deg={np.round(np.degrees(q), 1).tolist()}')
            return

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(JOINT_NAMES)
        msg.position = [float(v) for v in q]
        self.pub_move_j.publish(msg)

    def _reset_gripper_events(self):
        """清掉上一条夹爪命令的收尾事件，防止被当成本步的到位确认。"""
        self.g_confirmed_dir = None
        self.g_active_dir = None

    def converged(self, q_target) -> bool:
        """检查当前关节反馈是否在容差内到达目标关节角。"""
        if bool(self.g('dry_run')) or (self.plan_only and not self.use_moveit):
            return True
        if self.joints_fb is None:
            return False
        err = np.abs(np.asarray(self.joints_fb) - np.asarray(q_target))
        return bool(np.all(err < math.radians(float(self.g('joint_tol_deg')))))

    def next_step(self):
        """推进到下一步；流程结束时置 DONE 并设置自动冷却时间。"""
        self.idx += 1
        self.sent = False
        self.stable_t0 = None
        self._mi_phase = None
        self._mi_service_future = None
        if self.use_moveit:
            self._mi_clear_action_state()
        self._reset_gripper_events()
        if self.idx >= len(self.steps):
            self.busy = False
            self.next_auto_time = time.monotonic() + float(self.g('auto_cooldown_s'))
            self.set_state('DONE')
            self.get_logger().info('=== 抓取流程完成 ===')

    def abort(self, reason: str):
        """中止本轮抓取，取消在飞 MoveIt 目标并发布 ABORTED 状态。"""
        if self.use_moveit:
            self._mi_cancel_inflight()
        self.busy = False
        self.next_auto_time = time.monotonic() + float(self.g('auto_cooldown_s'))
        self.set_state('ABORTED:' + str(reason))
        self.get_logger().error(f'!!! 中止本轮: {reason}（臂保持当前位置）')


def main(args=None):
    """初始化 ROS 2 并运行 ArmNode 直到退出。"""
    rclpy.init(args=args)
    node = ArmNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
