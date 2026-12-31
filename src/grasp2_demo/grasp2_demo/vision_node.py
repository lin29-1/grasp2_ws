#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""视觉节点：Dabai DC1 RGB-D → YOLO-seg → GraspNet → 手眼变换 → TCP 目标。

一轮处理流程
============
1. 同步彩色图、对齐深度和 CameraInfo；必要时用 Extrinsics 做软件 D2C 兜底。
2. YOLO 分割所有目标实例（默认全部类别，可通过 target_classes 过滤）。
3. 对每个实例，只在膨胀后的实例掩码内采样点云送入 GraspNet，
   同时用**全场景点云**做夹爪碰撞过滤。
4. 将 GraspNet 候选变换到基座系：
       T_base_grasp = T_base_flange @ T_flange_cam @ T_cam_grasp
       T_base_tcp   = T_base_grasp @ R_grasp_tcp
   （TCP 原点=抓取中心，Z=接近方向，Y=两指开合方向）
5. 过滤：分数、夹爪开度、是否从下方穿入、工作空间、指尖离桌高度。
   用 tilt_penalty_weight 偏好接近竖直向下的抓取；max_tilt_deg=90 时
   允许竖直向下到水平侧抓，不限制必须垂直抓取。
6. 在 yaw_align_max_deg 允许范围内绕接近轴对齐当前腕部 yaw（减少 IK 难度和腕部大角度旋转），
   并对前 ik_check_max 个候选做 IK 可达性检查。
7. 发布最优目标、夹爪 3D marker、投影叠加图、基座系点云和相机 TF。

话题（默认命名空间 /grasp2）
===========================
订阅:
  /grasp2_camera/color/image_raw
  /grasp2_camera/depth/image_raw            (官方驱动已 D2C 对齐到彩色)
  /grasp2_camera/color/camera_info
  /grasp2_camera/depth/camera_info + /grasp2_camera/depth_to_color
  /grasp2/feedback/tcp_pose                  (tcp_offset=0，即法兰位姿)
  /grasp2/feedback/joint_states
  /grasp2/exec_state
发布:
  /grasp2/tcp_pose            geometry_msgs/PoseStamped  ★ 抓取中心 TCP 目标
  /grasp2/grasp_info          std_msgs/Float32MultiArray [score,width,depth,obj_top,obj_bottom,is_graspnet]
  /grasp2/markers             visualization_msgs/MarkerArray
  /grasp2/debug_image         sensor_msgs/Image (掩码+夹爪矩形)
  /grasp2/seg_image           sensor_msgs/Image (YOLO 半透明分割)
  /grasp2/scene_cloud_base    sensor_msgs/PointCloud2 (基座系彩色点云)
  /grasp2/vision_status       std_msgs/String
  /tf                         world/base_link -> 相机彩色光学系
"""
import copy
import math
import os
import time
from types import SimpleNamespace

import cv2
import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import Point, PoseStamped, TransformStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from orbbec_camera_msgs.msg import Extrinsics
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2, PointField
from std_msgs.msg import ColorRGBA, Float32MultiArray, String
from tf2_ros import TransformBroadcaster
from ultralytics import YOLO
from visualization_msgs.msg import Marker, MarkerArray

from .cloud_utils import (
    align_depth_to_color,
    cloud_from_depth,
    draw_gripper_rects,
    gripper_local_rects,
)
from .gripper_clearance import GripperClearanceModel
from .ik_solver import solve_ik
from .image_utils import depth_to_mm, image_to_numpy, numpy_to_image
from .math_utils import (
    approach_tilt_deg,
    flange_from_tcp,
    grasp_frame_from_tcp,
    matrix_to_pose_stamped,
    matrix_to_quat,
    pose_to_matrix,
    tcp_from_grasp,
    wrap_angle,
    yaw_of,
)
from .paths import WS

PALETTE = [
    (0, 255, 0), (255, 128, 0), (0, 128, 255),
    (255, 0, 255), (128, 255, 0), (0, 255, 255),
]


def load_hand_eye(path: str) -> np.ndarray:
    """读取眼在手上标定，返回 T_flange_cam（4x4）。

    兼容两种历史格式：
      * 顶层 ``T_flange_cam``: 4x4 矩阵（本工作空间默认格式）
      * ``T_base_camera.matrix``: piper_hand_eye 旧命名；当 mode=eye_in_hand 时，
        其 parent_frame=flange_link、child_frame=camera_color_optical_frame，
        矩阵语义仍是 T_flange_cam。
    """
    with open(path, 'r', encoding='utf-8') as f:
        doc = yaml.safe_load(f)
    if doc is None:
        raise ValueError(f'标定文件为空: {path}')
    if 'T_flange_cam' in doc:
        T = np.asarray(doc['T_flange_cam'], dtype=np.float64)
    elif 'T_base_camera' in doc and doc.get('mode') == 'eye_in_hand':
        T = np.asarray(doc['T_base_camera']['matrix'], dtype=np.float64)
    else:
        raise ValueError(f'无法识别的手眼标定格式（需要 T_flange_cam）: {path}')
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        raise ValueError(f'手眼矩阵无效: {path}')
    if np.linalg.det(T[:3, :3]) < 0:
        raise ValueError('手眼旋转矩阵行列式为负，请检查标定')
    return T


class VisionNode(Node):
    """视觉节点：RGB-D → YOLO 分割 → GraspNet/YOLO 几何抓取 → 手眼变换 → TCP 目标。"""
    def __init__(self):
        """声明参数、加载模型与手眼标定，并创建话题订阅/发布和定时器。"""
        super().__init__('vision_node')

        # ------------------------------------------------------------------
        # 参数：所有现场调整项都在 config/grasp2.yaml，逐项有中文注释。
        # ------------------------------------------------------------------
        p = self.declare_parameter
        p('yolo_model', '')
        p('graspnet_weights', '')
        p('hand_eye_file', '')
        p('target_classes', '')          # 逗号分隔，例如 'test_tube,red_block'；空=全部
        # 瓶盖（试管盖）专用：当前 models/best.pt 的 test_tube 标签标的就是黑色瓶盖。
        #   * cap_top_face_ratio：只用实例顶部这一比例高度带的点估计抓取中心/宽度，
        #     避免瓶盖侧面或管身把中心往外/往前拉偏；
        #   * cap_grasp_offset_base：瓶盖抓取点在 base 系的补偿（抓得太前时把 x 调负）。
        p('cap_classes', 'test_tube')     # 视为瓶盖的 YOLO 类名，逗号分隔
        p('cap_top_face_ratio', 0.15)     # 瓶盖只取顶部 15% 高度带
        p('cap_grasp_offset_base', [0.0, 0.0, 0.0])  # 瓶盖抓取点 base 系补偿
        p('conf_min', 0.45)
        p('yolo_device', 'auto')
        p('yolo_imgsz', 640)
        p('mask_dilate_px', 20)
        # 检测不再用固定频率定时器（那会把输出钉死在 1/detect_period）。
        # 改为“跑完一轮再按实测耗时排下一轮”：
        #   下一轮间隔 = clamp(耗时EMA * detect_backoff, detect_min_period, detect_period)
        # 即 detect_period 是最慢档（上一轮很慢时也最多等这么久），
        #    detect_min_period 是最快档（给回调/驱动留出空闲）。
        p('detect_period', 0.6)
        p('detect_adaptive', True)
        p('detect_min_period', 0.20)
        p('detect_backoff', 1.35)
        p('detect_ema_alpha', 0.3)
        p('log_period', 0.5)             # “耗时=/节拍=”INFO 日志限流秒数，0=每轮都打
        p('rgb_max_age_s', 1.0)          # 超过此年龄的 RGB-D 帧视为断流，不据此发目标
        p('num_view', 300)
        p('num_point', 20000)
        p('collision_thresh', 0.01)
        p('voxel_size', 0.01)
        p('top_k', 80)
        p('graspnet_device', 'auto')
        p('use_graspnet', True)            # false=不加载 GraspNet，只用 YOLO 掩码点云做几何抓取

        p('score_min', 0.05)
        p('enable_topdown_fallback', True)  # GraspNet 全无可行解时用分割点云做正上方兜底
        p('fallback_score', 0.10)
        p('fallback_width_margin', 0.015)
        p('fallback_min_width', 0.040)
        p('fallback_depth_m', 0.030)
        p('width_min', 0.015)
        p('width_max', 0.095)
        p('max_tilt_deg', 90.0)          # 0=仅垂直向下，90=允许到水平侧抓，>90 可从下往上
        p('tilt_penalty_weight', 0.35)   # 分数相同则优先从上方接近
        p('yaw_align_max_deg', 180.0)    # 绕接近轴对齐当前腕角的最大角度；非对称物体可调小
        p('yaw_penalty_weight', 0.20)
        p('recenter_grasp', True)        # 顶抓时把夹持中心重对中到物体中部
        p('grasp_offset_base', [0.0, 0.0, 0.0])
        p('tcp_offset_z_m', 0.125)       # 抓取中心 TCP 到 Piper 法兰沿 +Z 的距离
        p('finger_tip_offset_m', 0.1425) # 指尖到法兰距离（URDF: 0.0045+0.138）
        p('finger_half_span_m', 0.05)    # 两指开合半跨距
        p('finger_low_z_margin_m', 0.010) # 倾斜时指尖网格比理论尖点更低，保守扣除
        p('table_z_m', 0.0)
        p('tip_clearance', 0.005)        # 指尖尽量高于桌面；矮物体允许贴桌但不穿桌
        p('max_lift_above_obj_top_m', 0.025)  # 短物体可把 TCP 抬到物体顶以上此值（仍夹在指垫区）
        p('ws_box', [0.05, 0.65, -0.50, 0.50, 0.0, 0.65])
        p('path_box', [-0.05, 0.70, -0.60, 0.60, 0.0, 0.70])
        p('ik_pos_tol', 0.008)
        p('ik_ang_tol_deg', 3.0)
        p('ik_check_max', 8)
        p('ik_allow_numerical_fallback', False)  # 视觉筛选用解析 IK 即可；执行端仍会数值兜底
        p('check_pre_approach', True)
        p('approach_check_dist', 0.08)
        p('fallback_joints_deg', [0.0, 90.0, -70.0, 0.0, 65.0, 0.0])

        p('base_frame', 'base_link')
        p('camera_frame', 'grasp2_camera_color_optical_frame')
        p('image_topic', '/grasp2_camera/color/image_raw')
        p('depth_topic', '/grasp2_camera/depth/image_raw')
        p('camera_info_topic', '/grasp2_camera/color/camera_info')
        p('depth_info_topic', '/grasp2_camera/depth/camera_info')
        p('extrinsics_topic', '/grasp2_camera/depth_to_color')
        p('point_cloud_topic', '/grasp2_camera/depth_registered/points')
        p('flange_pose_topic', '/grasp2/feedback/tcp_pose')
        p('joint_states_topic', '/grasp2/feedback/joint_states')
        p('exec_state_topic', '/grasp2/exec_state')
        p('flange_pose_max_age', 3.0)
        p('pause_during_grasp', True)
        p('publish_tf', True)
        p('publish_markers', True)
        p('publish_debug', True)
        p('publish_seg', True)
        p('scene_cloud_max_hz', 5.0)

        g = lambda name: self.get_parameter(name).value
        self.g = g
        self.base_frame = str(g('base_frame'))
        self.camera_frame = str(g('camera_frame'))
        self.cap_classes = {s.strip() for s in str(g('cap_classes')).split(',') if s.strip()}

        # 抓持中心到指尖的距离决定是“指端夹”还是“指中部夹”：
        # tcp_offset_z_m 越小，抓持中心离指尖越近（默认 0.125 → 指尖上方 17.5mm）。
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

        # ------------------------------------------------------------------
        # 模型与标定：路径为空时使用工作空间根下的默认文件（可整体拷贝部署）。
        # ------------------------------------------------------------------
        self.use_graspnet = bool(g('use_graspnet'))
        model_path = str(g('yolo_model')) or str(WS / 'models' / 'best.pt')
        calib_path = str(g('hand_eye_file')) or str(WS / 'calib' / 'hand_eye.yaml')
        required = [('YOLO', model_path), ('手眼标定', calib_path)]
        weights_path = ''
        if self.use_graspnet:
            weights_path = str(g('graspnet_weights')) or str(WS / 'weights' / 'checkpoint-rs.tar')
            required.append(('GraspNet', weights_path))
        for label, path in required:
            if not os.path.isfile(path):
                raise FileNotFoundError(f'{label}文件不存在: {path}')

        self.yolo = YOLO(model_path)
        if getattr(self.yolo, 'task', None) != 'segment':
            self.get_logger().warn('YOLO 模型不是 segment 任务，将退回检测框掩码')
        self.get_logger().info(f'YOLO 模型: {model_path} | classes={self.yolo.names}')

        self.det = None
        if self.use_graspnet:
            # 延迟导入：use_graspnet=false 时不导入 torch/GraspNet，也不检查权重文件。
            from .graspnet import GraspNetDetector
            self.det = GraspNetDetector(
                weights_path,
                num_view=int(g('num_view')),
                num_point=int(g('num_point')),
                collision_thresh=float(g('collision_thresh')),
                voxel_size=float(g('voxel_size')),
                device=str(g('graspnet_device')),
            )
        else:
            self.get_logger().info(
                'GraspNet 已关闭（use_graspnet=false）：使用 YOLO 掩码点云 + PCA 正上方几何抓取')
        self.T_flange_cam = load_hand_eye(calib_path)
        self.get_logger().info(
            f'手眼标定: {calib_path} | 抓持中心距指尖 '
            f'{self.finger_tip_inset_m * 1000.0:.1f}mm')

        # ------------------------------------------------------------------
        # 状态缓存（回调只存数据；推理放到定时器中，避免阻塞图像回调）
        # ------------------------------------------------------------------
        self.latest = None                 # (color_bgr, depth_mm, K_color)
        self._rgbd_stamp = None          # 最近一次同步帧的相机时间戳
        self._rgbd_arrival = 0.0         # 最近一次同步帧的本地到达时刻(monotonic)
        self.K_color = None                # 单独缓存：camera_info 时间戳不必与每帧图像严格同步
        self.K_depth = None
        self.ex_rot = None
        self.ex_trans = None
        self.T_base_flange = None
        self.flange_monotonic = None
        self.joints = None
        self.joints_monotonic = None
        self.exec_state = 'IDLE'
        self.last_cloud_pub = 0.0

        # ------------------------------------------------------------------
        # 订阅
        # ------------------------------------------------------------------
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.VOLATILE)
        # 只同步彩色图与深度图。实测 Orbbec 驱动的 CameraInfo 时间戳可能比图像
        # 滞后约 0.3s，若把 CameraInfo 也放进严格同步器会导致整帧无法配对；
        # 内参在运行中几乎不变，单独缓存即可。
        self.sync = ApproximateTimeSynchronizer(
            [Subscriber(self, Image, str(g('image_topic')), qos_profile=qos),
             Subscriber(self, Image, str(g('depth_topic')), qos_profile=qos)],
            queue_size=10, slop=0.20)
        self.sync.registerCallback(self.cb_rgbd)

        self.create_subscription(CameraInfo, str(g('camera_info_topic')),
                                 self.cb_color_info, 10)
        self.create_subscription(CameraInfo, str(g('depth_info_topic')), self.cb_depth_info, 10)
        ex_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                            reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Extrinsics, str(g('extrinsics_topic')), self.cb_extrinsics, ex_qos)
        self.create_subscription(PoseStamped, str(g('flange_pose_topic')), self.cb_flange,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                            durability=DurabilityPolicy.VOLATILE))
        self.create_subscription(JointState, str(g('joint_states_topic')), self.cb_joints,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                            durability=DurabilityPolicy.VOLATILE))
        self.create_subscription(String, str(g('exec_state_topic')), self.cb_exec_state, 10)
        self.create_subscription(PointCloud2, str(g('point_cloud_topic')), self.cb_cloud, 5)

        # ------------------------------------------------------------------
        # 发布
        # ------------------------------------------------------------------
        self.pub_target = self.create_publisher(PoseStamped, 'tcp_pose', 10)
        self.pub_info = self.create_publisher(Float32MultiArray, 'grasp_info', 10)
        self.pub_cloud_base = self.create_publisher(PointCloud2, 'scene_cloud_base', 5)
        self.pub_status = self.create_publisher(
            String, 'vision_status',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                       reliability=ReliabilityPolicy.RELIABLE))
        self.pub_markers = self.create_publisher(MarkerArray, 'markers', 10) \
            if bool(g('publish_markers')) else None
        self.pub_debug = self.create_publisher(Image, 'debug_image', 10) \
            if bool(g('publish_debug')) else None
        self.pub_seg = self.create_publisher(Image, 'seg_image', 10) \
            if bool(g('publish_seg')) else None
        self.tf_broad = TransformBroadcaster(self) if bool(g('publish_tf')) else None

        # TF 必须比点云更新：即使 GraspNet 要 1~2 秒一轮，也要按 30Hz 重新发相机 TF。
        self.create_timer(1.0 / 30.0, self.tf_tick)
        # 检测周期自适应：固定 1.5s 定时器会把实际输出钉死在 0.67Hz，即使单轮只要
        # 0.2s；这里改成“跑完一轮再按耗时排下一轮”，既吃满算力又保留空闲。
        self._cycle_ema = None
        self._period_ema = None
        self._last_detect_start = None
        self._next_detect = time.monotonic()
        self._running = False
        self._last_cycle_log = 0.0
        self.arm_detect_timer(0.1)
        self.create_timer(0.02, self._detect_tick)
        self.get_logger().info(
            f'视觉节点就绪：目标话题 /{self.get_namespace().strip("/")}/tcp_pose '
            f'(frame={self.base_frame})')

    # ------------------------------------------------------------------
    # 回调
    # ------------------------------------------------------------------
    def cb_color_info(self, msg: CameraInfo):
        """缓存彩色相机内参矩阵 K。"""
        self.K_color = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)

    def cb_rgbd(self, img_msg: Image, depth_msg: Image):
        """同步 RGB-D 回调：只缓存消息，解码留到检测周期。

        驱动按 30Hz 出帧，而检测最快也只有几 Hz。在这里做 numpy 拷贝 +
        uint16->float32 转换等于白做 20 多遍（约 60MB/s 内存带宽）。
        缓存 msg 本身即可，rclpy 在 msg 存活期间保证 data 缓冲区有效。
        """
        if self.K_color is None:
            return
        if (int(img_msg.width), int(img_msg.height)) != \
                (int(depth_msg.width), int(depth_msg.height)):
            # 官方驱动已开 depth_registration=true 时不会走到这里；兜底见 _decode_rgbd。
            if self.K_depth is None or self.ex_rot is None:
                self.get_logger().warn(
                    f'深度 {depth_msg.width}x{depth_msg.height} 与彩色 '
                    f'{img_msg.width}x{img_msg.height} 未对齐，'
                    '且尚无 depth CameraInfo/Extrinsics', throttle_duration_sec=5.0)
                return
        self._rgbd_stamp = img_msg.header.stamp
        self._rgbd_arrival = time.monotonic()
        self.latest = (img_msg, depth_msg, self.K_color.copy())

    def _decode_rgbd(self):
        """把缓存的 RGB-D 消息解码成 OpenCV BGR + 毫米深度（每个检测周期一次）。"""
        img_msg, depth_msg, K = self.latest
        color = image_to_numpy(img_msg)
        if img_msg.encoding == 'rgb8':
            color = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
        depth = depth_to_mm(image_to_numpy(depth_msg))
        if depth.shape[:2] != color.shape[:2]:
            depth = align_depth_to_color(
                depth, self.K_depth, K, self.ex_rot, self.ex_trans, color.shape[:2])
        return color, depth, K

    def cb_depth_info(self, msg: CameraInfo):
        """缓存深度相机内参矩阵（软件 D2C 兜底用）。"""
        self.K_depth = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)

    def cb_extrinsics(self, msg: Extrinsics):
        """缓存 depth→color 外参（旋转矩阵与毫米平移）。"""
        # Orbbec Extrinsics：rotation 行优先 3x3，translation 单位毫米。
        self.ex_rot = np.asarray(msg.rotation, dtype=np.float64).reshape(3, 3)
        self.ex_trans = np.asarray(msg.translation, dtype=np.float64)

    def cb_flange(self, msg: PoseStamped):
        """缓存法兰反馈位姿与时间戳。"""
        try:
            self.T_base_flange = pose_to_matrix(msg.pose)
            self.flange_monotonic = time.monotonic()
        except ValueError as e:
            self.get_logger().warn(f'忽略非法法兰位姿: {e}', throttle_duration_sec=5.0)

    def cb_joints(self, msg: JointState):
        """缓存当前 6 关节角，供候选 IK 预筛使用。"""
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
            self.joints = np.asarray(q, dtype=np.float64)
            self.joints_monotonic = time.monotonic()

    def cb_exec_state(self, msg: String):
        """记录执行节点状态，执行中暂停视觉检测。"""
        self.exec_state = str(msg.data)

    # ------------------------------------------------------------------
    # 公共小工具
    # ------------------------------------------------------------------
    def _status(self, text: str):
        """发布 /grasp2/vision_status 状态字符串。"""
        self.pub_status.publish(String(data=str(text)))

    def _flange_fresh(self) -> bool:
        """判断法兰反馈是否存在且在允许时限内。"""
        if self.T_base_flange is None or self.flange_monotonic is None:
            return False
        return (time.monotonic() - self.flange_monotonic) < float(self.g('flange_pose_max_age'))

    def _current_joints(self) -> np.ndarray:
        """返回当前 6 关节角，缺失时返回 None。"""
        if self.joints is not None and self.joints_monotonic is not None and \
                (time.monotonic() - self.joints_monotonic) < 1.0:
            return self.joints
        return np.radians(np.asarray(self.g('fallback_joints_deg'), dtype=np.float64))

    def _in_box(self, xyz, key='ws_box') -> bool:
        """判断三维点是否位于工作空间盒内。"""
        b = self.g(key)
        return bool(b[0] <= xyz[0] <= b[1] and b[2] <= xyz[1] <= b[3]
                    and b[4] <= xyz[2] <= b[5])

    def _lowest_finger_tip_z(self, T_flange: np.ndarray) -> float:
        """法兰位姿 -> 夹爪碰撞网格最低点高度（base Z，米）。

        使用真实夹爪 STL 碰撞网格的凸包顶点，覆盖倾斜姿态下比中心尖点更低的
        指爪横截面与底座；网格不可用时才回退到解析近似 + 保守余量。
        """
        if self._gripper_clearance is not None:
            width = max(0.10, float(self.g('width_max')))
            return float(self._gripper_clearance.lowest_z(T_flange, width))
        p, R = T_flange[:3, 3], T_flange[:3, :3]
        tip = float(self.g('finger_tip_offset_m'))
        half = float(self.g('finger_half_span_m'))
        margin = float(self.g('finger_low_z_margin_m'))
        zs = [(p + R @ np.array([0.0, sy, tip]))[2] for sy in (half, -half)]
        return float(min(zs) - margin)

    def _align_yaw(self, T_tcp: np.ndarray, cur_yaw: float):
        """绕接近轴旋转 TCP，使法兰 yaw 尽量接近当前腕部 yaw。

        仅改变绕接近轴的 roll，不改变接近方向。对试管的等轴对称物体等效；
        非对称物体请把 yaw_align_max_deg 调小或设 0。
        返回 (对齐后的 T_tcp, 残余 yaw 误差 rad)。
        """
        d0 = abs(wrap_angle(yaw_of(T_tcp) - cur_yaw))
        lim_deg = float(self.g('yaw_align_max_deg'))
        if lim_deg <= 0.0 or d0 < math.radians(2.0):
            return T_tcp, d0

        axis = T_tcp[:3, 2].copy()
        lim = math.radians(min(lim_deg, 180.0))
        # 角度网格足够密（10°）即可，绕任意倾斜接近轴时也能得到稳定结果。
        n = max(8, int(math.ceil(math.degrees(lim) / 10.0)))
        angles = np.linspace(-lim, lim, 2 * n + 1)
        best_R = T_tcp[:3, :3]
        best_d = d0
        for phi in angles:
            R_axis = Rotation.from_rotvec(axis * float(phi)).as_matrix()
            R_new = R_axis @ T_tcp[:3, :3]
            d = abs(wrap_angle(math.atan2(R_new[1, 0], R_new[0, 0]) - cur_yaw))
            if d < best_d - 1e-6:
                best_R, best_d = R_new, d
        out = T_tcp.copy()
        out[:3, :3] = best_R
        return out, best_d

    # ------------------------------------------------------------------
    # 候选筛选与 IK 可达性
    # ------------------------------------------------------------------
    def _select_best(self, gg, cloud_base, T_bf, have_arm, is_cap=False, center_hint=None):
        """从 GraspNet 候选中选全场最优且 IK 可达的抓取。

        返回 dict:
          grasp(原始 GraspNet 对象), T_bg(对齐后抓取系), T_tcp, T_flange,
          eff, tilt_deg, yaw_err_deg, obj_top, obj_bottom
        无解返回 None。
        """
        g = self.g
        q_now = self._current_joints()
        max_tilt = max(1e-6, float(g('max_tilt_deg')))
        tilt_w = float(g('tilt_penalty_weight'))
        yaw_w = float(g('yaw_penalty_weight'))
        offset = np.asarray(g('grasp_offset_base'), dtype=np.float64)
        d_tcp = float(g('tcp_offset_z_m'))
        table_z = float(g('table_z_m'))
        clearance = float(g('tip_clearance'))
        T_fc = self.T_flange_cam

        obj_top = obj_bottom = None
        if cloud_base is not None and len(cloud_base) >= 30:
            zs = cloud_base[:, 2]
            obj_top = float(np.percentile(zs, 95))
            obj_bottom = float(np.percentile(zs, 5))

        candidates = []
        for gr in gg:
            if float(gr.score) < float(g('score_min')):
                continue
            if not (float(g('width_min')) <= float(gr.width) <= float(g('width_max'))):
                continue

            T_cg = np.eye(4)
            T_cg[:3, :3] = np.asarray(gr.rotation_matrix, dtype=np.float64)
            T_cg[:3, 3] = np.asarray(gr.translation, dtype=np.float64)
            T_bg = T_bf @ T_fc @ T_cg
            T_bt_raw = tcp_from_grasp(T_bg)
            raw_tilt = approach_tilt_deg(T_bt_raw)

            # 顶抓重对中：GraspNet 只见物体可见壳，常把中心放在顶缘。
            # 只在接近方向较接近竖直时执行，避免破坏侧抓的 x/y 位置。
            if bool(g('recenter_grasp')) and cloud_base is not None and \
                    obj_top is not None and obj_bottom is not None and raw_tilt < 45.0:
                dz = obj_top - obj_bottom
                if dz > 0.008:
                    band = cloud_base[cloud_base[:, 2] > obj_top - 0.30 * dz]
                    if len(band) >= 5:
                        T_bg[0, 3] = float(np.mean(band[:, 0]))
                        T_bg[1, 3] = float(np.mean(band[:, 1]))
                        T_bg[2, 3] = 0.5 * (obj_top + obj_bottom)

            T_bg[:3, 3] += offset
            T_bt = tcp_from_grasp(T_bg)
            tilt = approach_tilt_deg(T_bt)
            if tilt > max_tilt + 1e-6:
                continue

            if have_arm:
                T_bt, yaw_err = self._align_yaw(T_bt, yaw_of(T_bf))
                tilt = approach_tilt_deg(T_bt)
                if tilt > max_tilt + 1e-6:
                    continue
            else:
                yaw_err = 0.0

            T_flange = flange_from_tcp(T_bt, d_tcp)
            if not self._in_box(T_bt[:3, 3], 'ws_box') or \
                    not self._in_box(T_flange[:3, 3], 'ws_box'):
                continue

            # 指尖防插桌：沿 base +Z 抬高抓取中心；有物体高度时不超过物体顶。
            low_z = self._lowest_finger_tip_z(T_flange)
            need = table_z + clearance - low_z
            if need > 1e-5:
                if obj_top is not None:
                    max_lift = max(0.0, obj_top + float(g('max_lift_above_obj_top_m')) - float(T_bt[2, 3]))
                    lift = min(need, max_lift)
                else:
                    lift = need
                if lift > 1e-5:
                    T_bt[2, 3] += lift
                    T_flange = flange_from_tcp(T_bt, d_tcp)
                    low_z = self._lowest_finger_tip_z(T_flange)
            if low_z < table_z - 0.002:
                # 再不抬高就会让指尖穿桌，宁可丢弃该候选。
                continue

            T_bg_aligned = grasp_frame_from_tcp(T_bt)
            eff = float(gr.score)
            eff -= tilt_w * (tilt / max_tilt)
            eff -= yaw_w * (abs(yaw_err) / math.pi)
            candidates.append({
                'grasp': gr,
                'T_bg': T_bg_aligned,
                'T_tcp': T_bt,
                'T_flange': T_flange,
                'eff': float(eff),
                'tilt_deg': float(tilt),
                'yaw_err_deg': math.degrees(abs(yaw_err)),
                'obj_top': obj_top,
                'obj_bottom': obj_bottom,
                'source': 'graspnet',
            })

        candidates.sort(key=lambda c: c['eff'], reverse=True)

        # 只对最值得尝试的少量候选做 IK，避免 GraspNet 周期被拖长。
        for cand in candidates[:int(g('ik_check_max'))]:
            if have_arm:
                q_grasp = solve_ik(
                    cand['T_flange'], q_now,
                    pos_tol=float(g('ik_pos_tol')),
                    ang_tol_deg=float(g('ik_ang_tol_deg')),
                    near_weight=3.0, allow_numerical=bool(g('ik_allow_numerical_fallback')))
                if q_grasp is None:
                    continue
                if bool(g('check_pre_approach')):
                    T_pre = cand['T_tcp'].copy()
                    T_pre[:3, 3] -= cand['T_tcp'][:3, 2] * float(g('approach_check_dist'))
                    T_pre_flange = flange_from_tcp(T_pre, d_tcp)
                    if solve_ik(T_pre_flange, q_grasp,
                                pos_tol=float(g('ik_pos_tol')),
                                ang_tol_deg=float(g('ik_ang_tol_deg')),
                                near_weight=3.0, allow_numerical=bool(g('ik_allow_numerical_fallback'))) is None:
                        continue
            return cand

        # 只有 GraspNet 全部候选都不可行时，才启用分割点云正上方兜底。
        if bool(g('enable_topdown_fallback')) and have_arm:
            fb = self._topdown_fallback(cloud_base, T_bf, have_arm, is_cap=is_cap,
                                        center_hint=center_hint)
            if fb is not None:
                self.get_logger().warn(
                    'GraspNet 候选均未通过倾角/碰撞/IK；启用正上方兜底（可关闭）')
                return fb
        return None

    @staticmethod
    def _mask_center_base(mask, depth_mm, K, T_bc):
        """用分割掩码的 2D 质心反投影回 base 系，返回 (x,y,z)。

        瓶盖（尤其是黑色盖）深度非常稀疏时，深度点往往只落在盖子的某一侧
        边缘，点云中心会被拉偏十几毫米；2D 掩码轮廓是完整的，用质心 +
        掩码内有效深度中位数反投影更稳。无有效深度时返回 None。
        """
        m = np.asarray(mask, dtype=bool)
        d = np.asarray(depth_mm, dtype=np.float64)
        if m.shape[:2] != d.shape[:2]:
            m = cv2.resize(m.astype(np.uint8), (d.shape[1], d.shape[0]),
                           interpolation=cv2.INTER_NEAREST).astype(bool)
        if not m.any():
            return None
        zs = d[m] / 1000.0
        ok = np.isfinite(zs) & (zs > 0.05) & (zs < 2.0)
        if not ok.any():
            return None
        z = float(np.median(zs[ok]))
        ys, xs = np.nonzero(m)
        u, v = float(xs.mean()), float(ys.mean())
        p_cam = np.array([(u - K[0, 2]) * z / K[0, 0],
                          (v - K[1, 2]) * z / K[1, 1], z])
        return np.asarray(T_bc[:3, :3] @ p_cam + T_bc[:3, 3], dtype=np.float64)

    @staticmethod
    def _top_face_axes(band_xy):
        """从顶部点云 XY 估计物块面方向，返回 (center_xy, axes, mode)。

        正方体/近正方形顶面的协方差近似各向同性，PCA 两个特征值几乎相等，
        主轴会随机落到 45° 对角线，夹爪就会去夹物块的角。这里优先用凸包的
        最小外接旋转矩形（OBB）取**边方向**，边长/投影跨度小的轴排在前面；
        只有点太少或 OBB 退化时才退回 PCA。

        axes: [(unit_axis_xy, span_m), ...]，按跨度从短到长排序。
        """
        xy = np.asarray(band_xy, dtype=np.float64)
        if len(xy) == 0:
            return np.zeros(2), [], 'none'
        if len(xy) < 6:
            return np.mean(xy, axis=0), [], 'none'

        # 坐标转成毫米再交给 cv2（float32 在米级坐标下精度没必要浪费）。
        try:
            hull = cv2.convexHull((xy * 1000.0).astype(np.float32))
            if hull is not None and len(hull) >= 3:
                rect = cv2.minAreaRect(hull)
                (cx, cy), (w_mm, h_mm), _ = rect
                if min(float(w_mm), float(h_mm)) >= 3.0:
                    box = cv2.boxPoints(rect).astype(np.float64)
                    obb_axes = []
                    for edge in (box[1] - box[0], box[2] - box[1]):
                        n = float(np.linalg.norm(edge))
                        if n < 1e-6:
                            continue
                        ax = edge / n
                        proj = xy @ ax
                        span = float(np.percentile(proj, 95) - np.percentile(proj, 5))
                        obb_axes.append((ax, span))
                    if len(obb_axes) == 2:
                        obb_axes.sort(key=lambda item: item[1])
                        center = np.array([cx, cy], dtype=np.float64) / 1000.0
                        return center, obb_axes, 'obb'
        except cv2.error:
            pass

        # 退化回退：PCA。最小特征值对应短轴。
        center = np.mean(xy, axis=0)
        cov = np.cov((xy - center).T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = [0, 1] if eigvals[0] <= eigvals[1] else [1, 0]
        axes = []
        for ai in order:
            ax = np.asarray(eigvecs[:, ai], dtype=np.float64)
            n = float(np.linalg.norm(ax))
            if n < 1e-9:
                continue
            ax /= n
            proj = xy @ ax
            span = float(np.percentile(proj, 95) - np.percentile(proj, 5))
            axes.append((ax, span))
        return center, axes, 'pca'

    def _topdown_fallback(self, cloud_base, T_bf, have_arm, source='topdown_fallback',
                          is_cap=False, center_hint=None):
        """正上方几何抓取（YOLO-only 主路径 / GraspNet 无候选时的兜底）。

        做法：
          * 取实例顶部 30% 点；
          * 优先用 OBB 边方向估计物块面方向与中心（正方块不用随机 PCA 对角轴）；
          * 构造 Z 朝下的 TCP，枚举短/长轴与 ±180° 等效方向；
          * 0° 竖直不可达时，再按 10/20/30° 小倾角回退，扩大边缘/侧面抓取范围；
          * 用投影跨度估计夹爪宽度，宽度明显更大的对角/跨长轴候选降级；
          * 仍经过工作空间、指尖离桌、IK 可达性检查。
        """
        if cloud_base is None or len(cloud_base) < 30:
            return None
        g = self.g
        zs = cloud_base[:, 2]
        z_top = float(np.percentile(zs, 95))
        z_bottom = float(np.percentile(zs, 5))
        dz = z_top - z_bottom
        # 瓶盖（is_cap）：只用贴近盖顶的一层点，避免盖侧面/管身把中心拉偏。
        band_ratio = float(g('cap_top_face_ratio')) if is_cap else 0.30
        band = cloud_base[zs > z_top - max(0.004, band_ratio * max(dz, 0.0))]
        if len(band) < 10:
            band = cloud_base
        center_xy, axes, _axis_mode = self._top_face_axes(band[:, :2])
        if not axes:
            return None
        center_z = 0.5 * (z_top + z_bottom)
        if is_cap and center_hint is not None:
            # 瓶盖深度稀疏时点云中心会被边缘拉偏，优先用 2D 掩码质心反投影。
            center_xy = np.asarray(center_hint[:2], dtype=np.float64)
        if is_cap:
            # 瓶盖抓取点补偿（base 系）：抓得太前就把 x 调负，偏后则调正。
            cap_off = np.asarray(g('cap_grasp_offset_base'), dtype=np.float64)
            center_xy = center_xy + cap_off[:2]
            center_z = center_z + float(cap_off[2])

        q_now = self._current_joints()
        d_tcp = float(g('tcp_offset_z_m'))
        table_z = float(g('table_z_m'))
        cur_yaw = yaw_of(T_bf) if have_arm else 0.0

        # 竖直抓取 IK 的可用范围比相机视野小（Piper J5 只有 ±70°）。
        # 因此仍然优先 0° 竖直；只有竖直候选全部不可达时，才依次用
        # 10/20/30° 小倾角回退，把靠近视野边缘/侧面的物块也纳入可抓范围。
        tilt_cap = min(30.0, max(0.0, float(g('max_tilt_deg'))))
        tilt_schedule = [0.0] + [
            d for d in (10.0, 20.0, 30.0) if d <= tilt_cap + 1e-6
        ]

        def _try_tilt(tilt_deg):
            """在指定倾角下枚举正上方候选（两个面方向与开合符号）并做 IK/安全筛选。"""
            out = []
            for axis_rank, (y2, span) in enumerate(axes):
                width = float(np.clip(
                    span + float(g('fallback_width_margin')),
                    float(g('fallback_min_width')),
                    float(g('width_max'))))

                # 开合方向反号 = 绕接近轴转 180°，物体几何不变；两个方向都尝试 IK，
                # 再由 yaw 误差择优。当前腕部 yaw 靠近限位时，另一个方向常能通过。
                for sign in (1.0, -1.0):
                    yy = y2 * sign
                    y3 = np.array([yy[0], yy[1], 0.0], dtype=np.float64)
                    n_y = float(np.linalg.norm(y3))
                    if n_y < 1e-9:
                        continue
                    y3 /= n_y
                    z3 = np.array([0.0, 0.0, -1.0])
                    x3 = np.cross(y3, z3)
                    R0 = np.column_stack([x3, y3, z3])
                    tilt_signs = (-1.0, 1.0) if tilt_deg > 1e-6 else (1.0,)

                    for ts in tilt_signs:
                        R = R0
                        if tilt_deg > 1e-6:
                            # 绕水平开合轴 Y 倾斜：Y 保持水平，夹爪仍平行贴面；
                            # 只改变接近方向 Z，使腕部能向更远/更侧的目标伸展。
                            R = Rotation.from_rotvec(
                                y3 * (ts * math.radians(tilt_deg))).as_matrix() @ R0
                        T_bt = np.eye(4)
                        T_bt[:3, :3] = R
                        T_bt[:3, 3] = [float(center_xy[0]), float(center_xy[1]), center_z]
                        T_bt_pre = T_bt.copy()

                        T_flange = flange_from_tcp(T_bt, d_tcp)
                        if not self._in_box(T_bt[:3, 3], 'ws_box') or \
                                not self._in_box(T_flange[:3, 3], 'ws_box'):
                            continue

                        # 同一套指尖防穿桌逻辑
                        low_z = self._lowest_finger_tip_z(T_flange)
                        need = table_z + float(g('tip_clearance')) - low_z
                        if need > 1e-5:
                            max_lift = max(
                                0.0,
                                z_top + float(g('max_lift_above_obj_top_m')) - float(T_bt[2, 3]))
                            lift = min(need, max_lift)
                            if lift > 1e-5:
                                T_bt[2, 3] += lift
                                T_flange = flange_from_tcp(T_bt, d_tcp)
                                low_z = self._lowest_finger_tip_z(T_flange)
                        if low_z < table_z - 0.002:
                            continue
                        if have_arm:
                            if solve_ik(T_flange, q_now,
                                        pos_tol=float(g('ik_pos_tol')),
                                        ang_tol_deg=float(g('ik_ang_tol_deg')),
                                        near_weight=3.0,
                                        allow_numerical=bool(g('ik_allow_numerical_fallback'))) is None:
                                continue
                            # 预抓取点沿接近轴回退，倾斜时不再固定沿 base +Z。
                            # 用防穿桌抬升前的 TCP 计算，保持与旧版一致的预抓取高度，
                            # 避免在 J5 限位附近因多抬 17.5mm 而误判为不可达。
                            T_pre = T_bt_pre.copy()
                            T_pre[:3, 3] -= T_bt_pre[:3, 2] * float(g('approach_check_dist'))
                            if solve_ik(flange_from_tcp(T_pre, d_tcp), q_now,
                                        pos_tol=float(g('ik_pos_tol')),
                                        ang_tol_deg=float(g('ik_ang_tol_deg')),
                                        near_weight=3.0,
                                        allow_numerical=bool(g('ik_allow_numerical_fallback'))) is None:
                                continue

                        dy = abs(wrap_angle(yaw_of(T_bt) - cur_yaw))
                        out.append({
                            'dy': dy,
                            'width': width,
                            'axis_rank': axis_rank,
                            'tilt_deg': tilt_deg,
                            'T_bt': T_bt,
                            'T_flange': T_flange,
                        })
            return out

        candidates = []
        for tilt_deg in tilt_schedule:
            candidates = _try_tilt(tilt_deg)
            if candidates:
                break
        if not candidates:
            return None
        min_w = min(c['width'] for c in candidates)

        def _rank(c):
            """正上方候选排序键：优先贴面短轴、再 Y 偏移、再轴序号。"""
            # 对角夹的夹持宽度约是贴面夹的 1.4 倍。宽度超过最窄候选 12% 的
            # 候选降一档；同一档内再选离当前腕部 yaw 最小的，避免只按腕角
            # 选中对角方向。若短轴全部不可达，长轴候选仍能正常被选中。
            broad = 0 if c['width'] <= min_w * 1.12 + 1e-6 else 1
            return (broad, c['dy'], c['axis_rank'])

        chosen = min(candidates, key=_rank)
        T_bt = chosen['T_bt']
        T_flange = chosen['T_flange']
        width = chosen['width']
        dy = chosen['dy']
        T_bg = grasp_frame_from_tcp(T_bt)
        T_cg = np.linalg.inv(T_bf @ self.T_flange_cam) @ T_bg
        fake = SimpleNamespace(
            score=float(g('fallback_score')),
            width=width,
            depth=float(g('fallback_depth_m')),
            height=0.02,
            rotation_matrix=T_cg[:3, :3],
            translation=T_cg[:3, 3],
        )
        return {
            'grasp': fake,
            'T_bg': T_bg,
            'T_tcp': T_bt,
            'T_flange': T_flange,
            'eff': float(g('fallback_score')),
            'tilt_deg': float(chosen['tilt_deg']),
            'yaw_err_deg': math.degrees(dy),
            'obj_top': z_top,
            'obj_bottom': z_bottom,
            'source': source,
        }

    # ------------------------------------------------------------------
    # 自适应调度
    # ------------------------------------------------------------------
    def arm_detect_timer(self, delay=None):
        """记下下一轮检测的最早时刻。delay=None 时按上一轮实测耗时自适应。

        注意：Jazzy 的 rclpy.create_timer 没有 one_shot，所以这里不用“每轮重建
        定时器”，而是用一个 50Hz 轮询定时器比较截止时间，语义等价且开销可忽略。
        """
        hi = max(0.05, float(self.g('detect_period')))
        if delay is not None:
            gap = float(delay)
        elif not bool(self.g('detect_adaptive')):
            gap = hi
        else:
            lo = min(float(self.g('detect_min_period')), hi)
            est = self._cycle_ema if self._cycle_ema is not None else lo
            gap = min(max(est * float(self.g('detect_backoff')), lo), hi)
        self._next_detect = time.monotonic() + gap

    def _detect_tick(self):
        """检测调度入口：按截止时间触发 tick，并更新周期/耗时 EMA。"""
        if self._running or time.monotonic() < self._next_detect:
            return
        self._running = True
        t0 = time.monotonic()
        if self._last_detect_start is not None:
            per = t0 - self._last_detect_start
            if 0.001 < per < 10.0:
                aa = float(self.g('detect_ema_alpha'))
                self._period_ema = (per if self._period_ema is None
                                    else aa * per + (1.0 - aa) * per)
        self._last_detect_start = t0
        try:
            self.tick()
        finally:
            dt = time.monotonic() - t0
            # GRASPING/WAIT_CAMERA 的空转不算“耗时”，否则退出后会被 EMA 拖住。
            if dt > 0.02:
                a = float(self.g('detect_ema_alpha'))
                self._cycle_ema = (dt if self._cycle_ema is None
                                   else a * dt + (1.0 - a) * self._cycle_ema)
            self._running = False
            self.arm_detect_timer()

    # ------------------------------------------------------------------
    # 主检测周期
    # ------------------------------------------------------------------
    def tick(self):
        """执行一轮完整视觉检测：解码、YOLO、点云、抓取候选筛选与发布。"""
        t_cycle = time.monotonic()
        if bool(self.g('pause_during_grasp')) and self.exec_state.startswith('RUNNING'):
            self._status('GRASPING')
            return
        if self.latest is None:
            self.get_logger().info('等待同步 RGB-D 帧...', throttle_duration_sec=5.0)
            self._status('WAIT_CAMERA')
            if self.pub_debug is not None:
                blank = np.zeros((240, 640, 3), dtype=np.uint8)
                cv2.putText(blank, 'WAIT CAMERA', (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 0, 255), 2)
                self.pub_debug.publish(numpy_to_image(
                    blank, self.camera_frame, self.get_clock().now().to_msg(), 'bgr8'))
            return

        # 帧陈旧保护：现在是“按需解码”，self.latest 不会自动清空。若相机停帧或
        # 同步器断流，必须拒绝拿旧帧继续下发抓取点，否则臂会朝历史位置去抓。
        age = time.monotonic() - self._rgbd_arrival
        max_age = float(self.g('rgb_max_age_s'))
        if age > max_age:
            self._status('STALE_CAMERA')
            self.get_logger().warn(
                f'RGB-D 帧已 {age:.2f}s 未更新(>限 {max_age:.2f}s)，本轮不发布抓取目标',
                throttle_duration_sec=2.0)
            return

        color, depth, K = self._decode_rgbd()
        have_arm = self._flange_fresh()
        T_bf = self.T_base_flange if have_arm else np.eye(4)
        T_bc = T_bf @ self.T_flange_cam

        # 1) YOLO 分割
        target_names = {s.strip() for s in str(self.g('target_classes')).split(',') if s.strip()}
        names = self.yolo.names if isinstance(self.yolo.names, dict) else \
            {i: n for i, n in enumerate(self.yolo.names)}
        class_ids = [int(i) for i, name in names.items() if not target_names or name in target_names]
        if target_names and not class_ids:
            self.get_logger().warn(f'target_classes={sorted(target_names)} 不在模型类别 {list(names.values())} 中')
            self._status('BAD_CLASS_FILTER')
            return

        device_arg = None if str(self.g('yolo_device')).lower() == 'auto' else str(self.g('yolo_device'))
        try:
            yolo_res = self.yolo.predict(
                color, conf=float(self.g('conf_min')), classes=class_ids or None,
                device=device_arg, imgsz=int(self.g('yolo_imgsz')), verbose=False)[0]
        except Exception as e:
            self.get_logger().error(f'YOLO 推理失败: {e}')
            self._status('YOLO_ERROR')
            return

        n_obj = 0 if yolo_res.boxes is None else len(yolo_res.boxes)
        if n_obj == 0:
            self.publish_debug(color, [], K, 'no target')
            self.publish_markers([], T_bf, None)
            self._status('NO_TARGET')
            return

        order = sorted(range(n_obj), key=lambda i: -float(yolo_res.boxes.conf[i]))

        # 2) 全场景点云仅 GraspNet 碰撞过滤需要；纯 YOLO 模式跳过。
        cloud_full = None
        if self.use_graspnet:
            try:
                _, cloud_full = self.det.preprocess(color, depth, K, workspace_mask=None)
            except RuntimeError as e:
                self.get_logger().warn(str(e), throttle_duration_sec=5.0)

        # 3) 每个实例单独推理 + 筛选
        d_px = int(self.g('mask_dilate_px'))
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * max(1, d_px) + 1, 2 * max(1, d_px) + 1))
        results = []
        best = None

        for rank, i in enumerate(order):
            cls_id = int(yolo_res.boxes.cls[i])
            cls_name = str(names.get(cls_id, cls_id))
            conf = float(yolo_res.boxes.conf[i])
            is_cap = cls_name in self.cap_classes
            mask = self._instance_mask(yolo_res, i, color.shape[:2], kernel, d_px)
            if int(mask.sum()) < 80:
                continue
            # 未外扩的原始掩码：YOLO 几何抓取用它生成点云；瓶盖类再用它的 2D 质心定中心。
            mask_geom = (
                self._instance_mask(yolo_res, i, color.shape[:2], kernel, 0)
                if (is_cap or not self.use_graspnet) else None
            )
            cap_center = (
                self._mask_center_base(mask_geom, depth, K, T_bc)
                if is_cap and have_arm and mask_geom is not None else None
            )
            if self.use_graspnet:
                try:
                    end_points, cloud_obj = self.det.preprocess(
                        color, depth, K, workspace_mask=mask)
                except RuntimeError as e:
                    self.get_logger().warn(f'实例#{rank}: {e}', throttle_duration_sec=5.0)
                    continue

                cloud_base = None
                if have_arm and len(cloud_obj) >= 30:
                    cloud_base = (T_bc[:3, :3] @ cloud_obj.T + T_bc[:3, 3:4]).T

                try:
                    gg_raw = self.det.detect(end_points)
                    gg = self.det.postprocess(
                        gg_raw,
                        cloud_full if cloud_full is not None else cloud_obj,
                        top_k=int(self.g('top_k')))
                except Exception as e:
                    self.get_logger().error(f'GraspNet 后处理失败: {e}')
                    continue

                cand = self._select_best(gg, cloud_base, T_bf, have_arm, is_cap=is_cap,
                                        center_hint=cap_center)
            else:
                # 纯 YOLO 模式：不运行任何 GraspNet 前向/后处理。
                # 抓取方向/中心优先用未外扩的原始分割掩码：20px 外扩可能把
                # 旁边试管黑盖等点一并卷进来，把方块顶部 OBB 拉歪；原始点不足
                # （如透明物体/小目标）时再退回外扩掩码补点。
                cloud_obj = cloud_from_depth(depth, K, mask=mask_geom)
                if len(cloud_obj) < 30:
                    cloud_obj = cloud_from_depth(depth, K, mask=mask)
                if len(cloud_obj) < 30:
                    self.get_logger().warn(
                        f'实例#{rank}: 掩码内有效深度点不足 {len(cloud_obj)}', throttle_duration_sec=5.0)
                    continue
                cloud_base = (
                    (T_bc[:3, :3] @ cloud_obj.T + T_bc[:3, 3:4]).T
                    if have_arm else None
                )
                cand = (
                    self._topdown_fallback(
                        cloud_base, T_bf, have_arm, source='yolo_geometry',
                        is_cap=is_cap, center_hint=cap_center)
                    if cloud_base is not None else None
                )

            if cand is None:
                continue

            cand.update({
                'rank': rank,
                'class_id': cls_id,
                'class_name': cls_name,
                'conf': conf,
                'mask': mask,
            })
            results.append(cand)
            if best is None or cand['eff'] > best['eff']:
                best = cand

        # 4) 发布可视化
        stamp = (self._rgbd_stamp if self._rgbd_stamp is not None
                 else self.get_clock().now().to_msg())
        self.publish_seg(color, yolo_res, stamp)
        self.publish_debug(color, results, K, None if best is not None else 'no feasible grasp')
        self.publish_markers(results, T_bf, best)

        if not have_arm and not self.use_graspnet:
            self._status('WAIT_ARM')
            self.get_logger().info('YOLO 几何抓取需要新鲜法兰反馈；只显示分割，不发布 tcp_pose',
                                   throttle_duration_sec=10.0)
            return

        if best is None:
            self.get_logger().warn(
                f'本周期未找到可行抓取，耗时={time.monotonic() - t_cycle:.2f}s',
                throttle_duration_sec=3.0)
            self._status('NO_GRASP' if have_arm else 'NO_GRASP_VIS_ONLY')
            return

        if not have_arm:
            # 无新鲜法兰反馈时，基座系是假的（单位阵），绝不发布可执行目标。
            self._status('WAIT_ARM')
            self.get_logger().info('已找到抓取，但无新鲜法兰反馈；仅显示，不发布 tcp_pose',
                                   throttle_duration_sec=10.0)
            return

        # 5) 发布最终可执行目标
        target = matrix_to_pose_stamped(best['T_tcp'], self.base_frame, stamp)
        self.pub_target.publish(target)
        info = Float32MultiArray()
        info.data = [
            float(best['grasp'].score),
            float(best['grasp'].width),
            float(best['grasp'].depth),
            float(best['obj_top']) if best['obj_top'] is not None else float('nan'),
            float(best['obj_bottom']) if best['obj_bottom'] is not None else float('nan'),
            1.0 if best.get('source') == 'graspnet' else 0.0,
        ]
        self.pub_info.publish(info)
        source = best.get('source', '?')
        if source == 'graspnet':
            self._status('OK')
            score_desc = f"GN_score={best['grasp'].score:.2f} eff={best['eff']:.2f}"
        elif source == 'yolo_geometry':
            self._status('OK_YOLO')
            score_desc = f"YOLO_only conf={best['conf']:.2f}"
        else:
            self._status('OK_TOPDOWN')
            score_desc = f"TOP_fallback={best['grasp'].score:.2f} eff={best['eff']:.2f}"
        p = best['T_tcp'][:3, 3]
        now_log = time.monotonic()
        lp = max(0.0, float(self.g('log_period')))
        if lp <= 0 or now_log - self._last_cycle_log >= lp:
            self._last_cycle_log = now_log
            self.get_logger().info(
                f"耗时={time.monotonic() - t_cycle:.2f}s "
                f"节拍={(1.0 / self._period_ema) if self._period_ema else 0:.1f}Hz | "
                f"最佳抓取[{source}]: "
                f"{best['class_name']} conf={best['conf']:.2f} {score_desc} "
                f"width={best['grasp'].width:.3f}m tilt={best['tilt_deg']:.1f}° | "
                f"tcp=({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f})m")

    # ------------------------------------------------------------------
    # 可视化
    # ------------------------------------------------------------------
    def _instance_mask(self, res, i, hw, kernel, d_px):
        """生成第 i 个实例的布尔掩码（分割多边形或退化为检测框），并按需外扩。"""
        H, W = hw
        mask = np.zeros((H, W), dtype=np.uint8)
        if getattr(res, 'masks', None) is not None:
            cv2.fillPoly(mask, [res.masks.xy[i].astype(np.int32)], 1)
        else:
            x1, y1, x2, y2 = res.boxes.xyxy[i].cpu().numpy().astype(int)
            mask[max(0, y1):min(H, y2), max(0, x1):min(W, x2)] = 1
        if d_px > 0:
            mask = cv2.dilate(mask, kernel)
        return mask.astype(bool)

    def publish_seg(self, color, res, stamp):
        """发布 YOLO 半透明分割叠加图 /grasp2/seg_image。"""
        if self.pub_seg is None:
            return
        vis = color.copy()
        if getattr(res, 'masks', None) is None:
            self.pub_seg.publish(numpy_to_image(vis, self.camera_frame, stamp, 'bgr8'))
            return
        overlay = color.copy()
        for i in range(len(res.masks.xy)):
            col = PALETTE[i % len(PALETTE)]
            cv2.fillPoly(overlay, [res.masks.xy[i].astype(np.int32)], col)
        vis = cv2.addWeighted(overlay, 0.45, color, 0.55, 0)
        names = self.yolo.names if isinstance(self.yolo.names, dict) else \
            {i: n for i, n in enumerate(self.yolo.names)}
        for i in range(len(res.masks.xy)):
            col = PALETTE[i % len(PALETTE)]
            poly = res.masks.xy[i].astype(np.int32)
            cv2.polylines(vis, [poly], True, col, 2)
            cls_id = int(res.boxes.cls[i])
            conf = float(res.boxes.conf[i])
            x, y = poly[:, 0].min(), poly[:, 1].min()
            cv2.putText(vis, f'{names.get(cls_id, cls_id)} {conf:.2f}',
                        (int(x), max(20, int(y) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        self.pub_seg.publish(numpy_to_image(vis, self.camera_frame, stamp, 'bgr8'))

    @staticmethod
    def _score_text(r):
        """给叠加图生成清晰的评分文本。

        GN   = GraspNet 原始预测分数（未含倾角/yaw 惩罚）
        TOP  = GraspNet 无可行候选时启用的正上方兜底
        YOLO = 关闭 GraspNet 后，仅由 YOLO 掩码点云直接计算的几何抓取
        """
        source = r.get('source')
        if source == 'graspnet':
            return f"GN={float(r['grasp'].score):.2f} eff={float(r['eff']):.2f}"
        if source == 'yolo_geometry':
            return f"YOLO conf={float(r.get('conf', 0.0)):.2f}"
        return f"TOP={float(r['grasp'].score):.2f} eff={float(r['eff']):.2f}"

    @staticmethod
    def _marker_text(r):
        """RViz 3D 视图使用极短的单行标签。"""
        source = r.get('source')
        if source == 'graspnet':
            return f"GN={float(r['grasp'].score):.2f}"
        if source == 'yolo_geometry':
            return 'YOLO'
        return f"TOP={float(r['grasp'].score):.2f}"

    def publish_debug(self, color, results, K, note):
        """发布掩码轮廓、夹爪投影矩形与评分文本叠加图 /grasp2/debug_image。"""
        if self.pub_debug is None:
            return
        vis = color.copy()
        for r in results:
            col = PALETTE[r['rank'] % len(PALETTE)]
            cnts, _ = cv2.findContours(r['mask'].astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, col, 1)
            # 把对齐后的 grasp 位姿投回当前相机系，矩形就和执行姿态一致。
            T_cam_grasp = np.linalg.inv(self.T_base_flange @ self.T_flange_cam) \
                if self._flange_fresh() else np.linalg.inv(self.T_flange_cam)
            T_cg = T_cam_grasp @ r['T_bg']
            gvis = copy.copy(r['grasp'])
            gvis.rotation_matrix = T_cg[:3, :3]
            gvis.translation = T_cg[:3, 3]
            s = float(np.clip(r['grasp'].score, 0.0, 1.0))
            gcol = (int(255 * (1 - s)), 0, int(255 * s))
            draw_gripper_rects(vis, gvis, K, gcol, thickness=3)
            score_txt = self._score_text(r)
            cv2.putText(vis, f"#{r['rank']} {r['class_name']}  {score_txt}  tilt={r['tilt_deg']:.0f}deg",
                        (20, 30 + 24 * r['rank']), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, gcol, 2)
        if note:
            cv2.putText(vis, note, (20, vis.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2)
        self.pub_debug.publish(numpy_to_image(
            vis, self.camera_frame, self.get_clock().now().to_msg(), 'bgr8'))

    def publish_markers(self, results, T_bf, best):
        """发布 3D 抓取框、标签与目标箭头 MarkerArray。"""
        if self.pub_markers is None:
            return
        stamp = self.get_clock().now().to_msg()
        ma = MarkerArray()
        # 每周期先清空：若多实例 -> 单实例切换，旧 rank 的 text/line marker 不会残留。
        clear = Marker()
        clear.header.frame_id = self.base_frame
        clear.header.stamp = stamp
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)

        for r in results:
            T_bg = r['T_bg']
            col = ColorRGBA(r=0.0, g=1.0, b=0.2, a=0.9) if best is not None and r is best \
                else ColorRGBA(r=1.0, g=0.6, b=0.0, a=0.8)
            lines = Marker()
            lines.header.frame_id = self.base_frame
            lines.header.stamp = stamp
            lines.ns = 'grasp_candidates'
            lines.id = 10 + int(r['rank'])
            lines.type = Marker.LINE_LIST
            lines.action = Marker.ADD
            lines.scale.x = 0.003
            lines.color = col
            for rect in gripper_local_rects(r['grasp'].width, r['grasp'].depth):
                pts = [T_bg @ np.array([x, y, 0.002, 1.0]) for x, y in rect]
                for a, b in zip(pts, pts[1:] + pts[:1]):
                    lines.points.extend([
                        Point(x=float(a[0]), y=float(a[1]), z=float(a[2])),
                        Point(x=float(b[0]), y=float(b[1]), z=float(b[2])),
                    ])
            ma.markers.append(lines)

            txt = Marker()
            txt.header = lines.header
            txt.ns = 'grasp_text'
            txt.id = 100 + int(r['rank'])
            txt.type = Marker.TEXT_VIEW_FACING
            txt.action = Marker.ADD
            txt.pose.position.x, txt.pose.position.y, txt.pose.position.z = \
                float(T_bg[0, 3]), float(T_bg[1, 3]), float(T_bg[2, 3] + 0.045)
            txt.pose.orientation.w = 1.0
            # 极短分数标签，避免 3D 文字横跨机械臂而被遮挡成碎片。
            txt.scale.z = 0.022
            txt.color = col
            txt.text = self._marker_text(r)
            ma.markers.append(txt)

        if best is not None:
            T = best['T_tcp']
            arrow = Marker()
            arrow.header.frame_id = self.base_frame
            arrow.header.stamp = stamp
            arrow.ns = 'tcp_target'
            arrow.id = 0
            arrow.type = Marker.ARROW
            arrow.action = Marker.ADD
            arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.06, 0.012, 0.012
            arrow.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=1.0)
            p0 = T[:3, 3]
            p1 = p0 + T[:3, 2] * 0.06
            arrow.points = [
                Point(x=float(p0[0]), y=float(p0[1]), z=float(p0[2])),
                Point(x=float(p1[0]), y=float(p1[1]), z=float(p1[2])),
            ]
            ma.markers.append(arrow)
        self.pub_markers.publish(ma)

    # ------------------------------------------------------------------
    # TF 与基座系点云
    # ------------------------------------------------------------------
    def tf_tick(self):
        """根据手眼链发布 base_link→相机彩色光学系的 TF。"""
        if self.tf_broad is None or not self._flange_fresh():
            return
        T_bc = self.T_base_flange @ self.T_flange_cam
        q = matrix_to_quat(T_bc[:3, :3])
        msg = TransformStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame
        msg.child_frame_id = self.camera_frame
        msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = \
            (float(v) for v in T_bc[:3, 3])
        msg.transform.rotation.x, msg.transform.rotation.y, msg.transform.rotation.z, msg.transform.rotation.w = \
            (float(v) for v in q)
        self.tf_broad.sendTransform(msg)

    def cb_cloud(self, msg: PointCloud2):
        """消费驱动彩色点云，变换到 base_link 后重发（避免 RViz 多父 TF 问题）。"""
        if self.pub_cloud_base.get_subscription_count() == 0:
            # RViz 关掉 SceneCloud 时整条链路（DDS 反序列化 + Python 逐点变换）都是
            # 白做功，直接丢帧；重新勾选订阅后自动恢复。
            return
        if not self._flange_fresh():
            return
        # Python 逐点变换 30 万级点云较耗 CPU；RViz 5Hz 已足够流畅。
        now = time.monotonic()
        period = 1.0 / max(0.1, float(self.g('scene_cloud_max_hz')))
        if now - self.last_cloud_pub < period:
            return
        self.last_cloud_pub = now
        offsets = {f.name: int(f.offset) for f in msg.fields}
        if not {'x', 'y', 'z'} <= set(offsets):
            return
        rgb_name = 'rgb' if 'rgb' in offsets else ('rgba' if 'rgba' in offsets else None)
        stride = int(msg.point_step)
        n = int(msg.width) * int(msg.height)
        if stride <= 0 or len(msg.data) < n * stride:
            return
        raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(-1, stride)[:n]

        def f32(name):
            """按字段偏移从 PointCloud2 原始字节中读取 float32 列。"""
            off = offsets[name]
            return raw[:, off:off + 4].copy().view('<f4').ravel()

        xyz = np.stack([f32('x'), f32('y'), f32('z')], axis=1).astype(np.float64)
        ok = np.isfinite(xyz).all(axis=1) & (np.abs(xyz).sum(axis=1) > 0)
        if not np.any(ok):
            return
        xyz = xyz[ok]
        T_bc = self.T_base_flange @ self.T_flange_cam
        Pb = (T_bc[:3, :3] @ xyz.T).T + T_bc[:3, 3]

        out = np.zeros((len(Pb), 16), dtype=np.uint8)
        out[:, 0:12] = np.ascontiguousarray(Pb, dtype='<f4').view(np.uint8).reshape(-1, 12)
        if rgb_name is not None:
            off = offsets[rgb_name]
            out[:, 12:16] = raw[ok, off:off + 4]

        m = PointCloud2()
        m.header.frame_id = self.base_frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.height = 1
        m.width = len(Pb)
        m.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        m.is_bigendian = False
        m.point_step = 16
        m.row_step = 16 * len(Pb)
        m.is_dense = True
        m.data = out.tobytes()
        self.pub_cloud_base.publish(m)


def main(args=None):
    """初始化 ROS 2 并运行 VisionNode。"""
    rclpy.init(args=args)
    node = None
    try:
        node = VisionNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:
        # ROS 收到 SIGINT 时 context 可能先关闭，正在 take_message 的 spin 会抛
        # RuntimeError；仅在 context 仍有效时继续抛出真实异常。
        if rclpy.ok():
            raise
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
