# -*- coding: utf-8 -*-
"""grasp2 一键启动：Dabai DC1 + Piper 驱动 + 视觉 + MoveIt + 执行 + 夹爪 + RViz。

默认是“可识别、可规划、不可运动”的安全模式：
  * 臂驱动会启动并发布反馈，但 auto_enable=false、control_enabled=false；
  * arm_node 以 dry_run=true 运行，可以手动 trigger 查看完整规划日志，
    但不会调用 MoveIt、不会发布任何运动/夹爪命令；
  * 必须显式传 allow_motion:=true 后，才会真正使能臂并允许执行。

默认路径规划使用 MoveIt 2（位姿目标 IK + OMPL + 桌面碰撞场景）：
  * move_group + moveit_bridge + agx_arm_moveit 随 launch 自动启动；
  * 抓取/抬升以 MoveIt 位姿约束直接规划，不再构造 hover/pre-grasp 分段；
  * 放置为“正上方悬停 → 竖直笛卡尔下放 → 释放 → 竖直笛卡尔抬起”；
  * 执行时通过 arm_controller/follow_joint_trajectory → 默认 50Hz control/move_j
    关节流下发（moveit_bridge.ctrl_rate）；
  * use_moveit:=false 仅保留作旧解析 IK + control/move_j 调试回退。

常用命令（先 source setup.bash）：
  ros2 launch grasp2_demo demo.launch.py                       # 安全 dry-run 模式
  ros2 launch grasp2_demo demo.launch.py plan_only:=true       # 真实 MoveIt 规划但不动臂
  ros2 launch grasp2_demo demo.launch.py allow_motion:=true    # 允许真机运动，仍需手动 trigger
  ros2 launch grasp2_demo demo.launch.py use_moveit:=false     # 回退旧 IK+move_j
  ros2 launch grasp2_demo demo.launch.py start_camera:=false   # 复用已有相机驱动
  ros2 launch grasp2_demo demo.launch.py start_arm:=false      # 无机械臂（仅视觉/可视化）
  ros2 launch grasp2_demo demo.launch.py rviz:=false
  # 指尖抓瓶盖（需要瓶盖 YOLO-seg 权重；target_classes 填模型里的实际类名）
  ros2 launch grasp2_demo demo.launch.py grasp_profile:=fingertip \
      yolo_model:=/abs/path/cap.pt target_classes:=bottle_cap
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    GroupAction,
    IncludeLaunchDescription,
    OpaqueFunction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node, PushRosNamespace
from launch_ros.parameter_descriptions import ParameterValue


NS = 'grasp2'


def as_bool(value) -> bool:
    """把 LaunchConfiguration 字符串解析为布尔值。"""
    return str(value).strip().lower() in ('1', 'true', 'yes', 'on')


def setup_nodes(context, *args, **kwargs):
    """根据 launch 参数解析配置档并组装相机/机械臂/视觉/执行/夹爪/RViz 节点。"""
    g = lambda name: LaunchConfiguration(name).perform(context)
    pkg = get_package_share_directory('grasp2_demo')
    params = os.path.join(pkg, 'config', 'grasp2.yaml')
    profile_name = str(g('grasp_profile')).strip().lower()
    profile_names = {
        'standard': None,
        'fingertip': os.path.join(pkg, 'config', 'fingertip.yaml'),
    }
    if profile_name not in profile_names:
        raise RuntimeError(
            f'未知 grasp_profile={profile_name!r}，可选: {sorted(profile_names)}')
    profile = profile_names[profile_name]
    orb = get_package_share_directory('orbbec_camera')
    ctrl = get_package_share_directory('agx_arm_ctrl')
    desc = get_package_share_directory('agx_arm_description')
    agx_mv = get_package_share_directory('agx_arm_moveit')

    start_camera = as_bool(g('start_camera'))
    start_arm = as_bool(g('start_arm'))
    start_vision = as_bool(g('start_vision'))
    start_executor = as_bool(g('start_executor'))
    start_gripper = as_bool(g('start_gripper'))
    start_rviz = as_bool(g('rviz'))
    allow_motion = as_bool(g('allow_motion'))
    use_moveit = as_bool(g('use_moveit'))
    plan_only = as_bool(g('plan_only'))
    # allow_motion=false 默认 dry_run；plan_only=true 需要真实调用 MoveIt，但不动臂。
    dry_run = as_bool(g('dry_run')) or ((not allow_motion) and (not plan_only))
    auto_execute = as_bool(g('auto_execute'))
    can_port = g('can_port')
    camera_name = g('camera_name')
    start_moveit = use_moveit and (start_arm or start_executor)
    try:
        sp = float(g('speed_percent'))
    except (TypeError, ValueError):
        sp = 15.0
    # 固件内部速度：默认与 speed_percent 相同（这是之前实测丝滑的行为）。
    # 只有显式传 firmware_speed_percent 时才解耦（如 100）。
    fw_speed = str(g('firmware_speed_percent')).strip() or g('speed_percent')
    vel_scale = (sp / 100.0) if sp > 0.0 else 0.15
    vel_scale = max(0.02, min(1.0, vel_scale))

    nodes = []

    # ------------------------------------------------------------------
    # 1) Dabai DC1 官方驱动
    #    深度原生档位必须用 640x400（640x480 在该设备上会失败）；
    #    depth_registration=true 后 /depth/image_raw 与彩色 640x480 对齐。
    #    publish_tf=false：相机 TF 由 vision_node 根据手眼标定统一发布。
    # ------------------------------------------------------------------
    if start_camera:
        nodes.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(orb, 'launch', 'dabai.launch.py')),
            launch_arguments={
                'camera_name': camera_name,
                'uvc_backend': 'auto',
                'enable_color': 'true',
                'enable_depth': 'true',
                'enable_ir': 'false',
                'depth_registration': 'true',
                'color_width': '640',
                'color_height': '480',
                'color_fps': '30',
                'depth_width': '640',
                'depth_height': '400',
                'depth_fps': '30',
                'enable_point_cloud': 'false',
                'enable_colored_point_cloud': 'true',
                'publish_tf': 'false',
                'log_level': 'info',
            }.items(),
        ))

    # ------------------------------------------------------------------
    # 2) Piper 官方 agx_arm_ctrl 驱动
    #    放到 /grasp2 命名空间，话题为 /grasp2/feedback/* 与 /grasp2/control/*。
    #    tcp_offset 必须为 0：手眼标定和视觉反馈都以法兰为基准。
    #    安全模式下只读取反馈，不使能也不接受控制。
    # ------------------------------------------------------------------
    if start_arm:
        nodes.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(ctrl, 'launch', 'start_single_agx_arm.launch.py')),
            launch_arguments={
                'namespace': NS,
                'can_port': can_port,
                'arm_type': 'piper',
                'effector_type': 'agx_gripper',
                # 固件内部速度上限：默认 = speed_percent（旧的已验证行为）。
                # 实测把固件放到 100% 反而会让每拍目标被固件“猛追”而抖，
                # 所以默认不解耦；确需实验再显式传 firmware_speed_percent:=100。
                'speed_percent': fw_speed,
                # plan_only 永远不使能机械臂，即使显式传了 allow_motion:=true。
                'auto_enable': 'true' if (allow_motion and not plan_only) else 'false',
                'control_enabled': 'true' if (allow_motion and not plan_only) else 'false',
                'tcp_offset': '[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]',
                'log_level': 'info',
            }.items(),
        ))

        # MoveIt 模式下由 agx_arm_moveit 的 RSP 发布统一 URDF（含 tcp_link 与夹爪）；
        # 非 MoveIt 模式仍使用简单的 piper_with_gripper URDF。
        if not start_moveit:
            xacro_path = os.path.join(
                desc, 'agx_arm_urdf', 'piper', 'urdf',
                'piper_with_gripper_description.xacro')
            nodes.append(Node(
                package='robot_state_publisher',
                executable='robot_state_publisher',
                name='robot_state_publisher',
                namespace=NS,
                output='screen',
                parameters=[{
                    # 使用 URDF 原生 world/base_link，保证与 MoveIt 内部规划帧一致；
                    # 与旧工作空间通过 /grasp2 话题命名空间及 CAN/相机独占隔离。
                    'robot_description': ParameterValue(
                        Command(['xacro ', xacro_path]), value_type=str),
                }],
                remappings=[('joint_states', 'feedback/joint_states')],
            ))

    # ------------------------------------------------------------------
    # 2.1) MoveIt 2 路径规划栈（默认启用）
    #      RSP(含 tcp_link/夹爪) + move_group(无 octomap) +
    #      moveit_bridge(FollowJointTrajectory -> control/move_j)
    # ------------------------------------------------------------------
    if start_moveit:
        # agx_arm_moveit 的 rsp.launch.py 本身不带 namespace 参数，用
        # PushRosNamespace 确保它发布 /grasp2/robot_description 并订阅
        # /grasp2/feedback/joint_states（TF 仍是全局 /tf 的 world/base_link）。
        nodes.append(GroupAction(actions=[
            PushRosNamespace(NS),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(agx_mv, 'launch', 'rsp.launch.py')),
                launch_arguments={
                    'arm_type': 'piper',
                    'effector_type': 'agx_gripper',
                    'revo2_type': 'left',
                    'tcp_offset': '[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]',
                    'follow': 'true',
                    'feedback_topic': 'feedback/joint_states',
                    'control_topic': 'control/joint_states',
                    'frame_prefix': '',
                }.items(),
            ),
        ]))
        nodes.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(pkg, 'launch', 'moveit_group.launch.py')),
            launch_arguments={
                'namespace': NS,
                'arm_type': 'piper',
                'effector_type': 'agx_gripper',
                'revo2_type': 'left',
                'tcp_offset': '[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]',
                'follow': 'true',
                'feedback_topic': 'feedback/joint_states',
                'control_topic': 'control/joint_states',
                'allow_trajectory_execution': (
                    'true' if (allow_motion and not plan_only) else 'false'),
            }.items(),
        ))
        # 注意：这里不要传 name=。ros2 launch 的 name= 会生成进程级的
        # `-r __node:=moveit_bridge` 重映射，它会覆盖该进程内**所有**节点的名字。
        # moveit_bridge 进程里有两个节点（主节点 + _FeedbackCache 独立反馈节点），
        # 传 name= 会让两个都变成 /grasp2/moveit_bridge，重名导致
        # `ros2 node info` 只认一个、`ros2 param set` 目标不确定。
        # 主节点构造函数已经用了 'moveit_bridge'，命名空间由 namespace=NS 提供，
        # 所以去掉 name= 后完整名仍是 /grasp2/moveit_bridge，不会变。
        nodes.append(Node(
            package='grasp2_demo',
            executable='moveit_bridge',
            namespace=NS,
            output='screen',
            parameters=[params] + ([profile] if profile else []),
        ))

    # ------------------------------------------------------------------
    # 3) 视觉节点：YOLO + GraspNet + 手眼 → /grasp2/tcp_pose
    # ------------------------------------------------------------------
    if start_vision:
        overrides = {}
        if g('yolo_model'):
            overrides['yolo_model'] = g('yolo_model')
        if g('hand_eye_file'):
            overrides['hand_eye_file'] = g('hand_eye_file')
        if g('graspnet_weights'):
            overrides['graspnet_weights'] = g('graspnet_weights')
        if g('use_graspnet'):
            overrides['use_graspnet'] = as_bool(g('use_graspnet'))
        if g('target_classes'):
            overrides['target_classes'] = g('target_classes')
        vector = [params] + ([profile] if profile else []) + ([overrides] if overrides else [])
        nodes.append(Node(
            package='grasp2_demo',
            executable='vision_node',
            name='vision_node',
            namespace=NS,
            output='screen',
            parameters=vector,
        ))

    # ------------------------------------------------------------------
    # 4) 抓取执行节点：订阅 /grasp2/tcp_pose，MoveIt 规划并执行
    # ------------------------------------------------------------------
    if start_executor:
        nodes.append(Node(
            package='grasp2_demo',
            executable='arm_node',
            name='arm_node',
            namespace=NS,
            output='screen',
            parameters=[params] + ([profile] if profile else []) + [{
                'dry_run': bool(dry_run),
                'auto_execute': bool(auto_execute),
                'use_moveit': bool(use_moveit),
                'plan_only': bool(plan_only),
                'moveit_velocity_scale': float(vel_scale),
                'moveit_accel_scale': float(vel_scale),
            }],
        ))

    # ------------------------------------------------------------------
    # 5) 夹爪 200Hz 流式控制（只在允许真机运动时启动）
    # ------------------------------------------------------------------
    if start_arm and start_gripper and allow_motion and not dry_run and not plan_only:
        nodes.append(Node(
            package='grasp2_demo',
            executable='gripper_node',
            name='gripper_node',
            namespace=NS,
            output='screen',
            parameters=[params] + ([profile] if profile else []) + [{'can_port': can_port}],
        ))

    # ------------------------------------------------------------------
    # 6) RViz：机器人 + 基座系彩色点云 + 抓取 marker + 目标 + 图像面板
    # ------------------------------------------------------------------
    if start_rviz:
        nodes.append(Node(
            package='rviz2',
            executable='rviz2',
            name='grasp2_rviz',
            output='screen',
            arguments=['-d', os.path.join(pkg, 'rviz', 'grasp2.rviz')],
        ))

    return nodes


def generate_launch_description():
    """声明所有启动参数；默认安全模式不会让机械臂运动。"""
    args = [
        DeclareLaunchArgument('start_camera', default_value='true'),
        DeclareLaunchArgument('start_arm', default_value='true'),
        DeclareLaunchArgument('start_vision', default_value='true'),
        DeclareLaunchArgument('start_executor', default_value='true'),
        DeclareLaunchArgument('start_gripper', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('allow_motion', default_value='false',
                              description='必须显式 true 才使能机械臂并允许执行节点发控制命令'),
        DeclareLaunchArgument('use_moveit', default_value='true',
                              description='true=纯 MoveIt 位姿 IK+路径规划；false=仅调试用旧解析 IK+move_j'),
        DeclareLaunchArgument('plan_only', default_value='false',
                              description='true=真实调用 MoveIt 规划(含场景/位姿 IK/避障)但不执行'),
        DeclareLaunchArgument('dry_run', default_value='false',
                              description='true=只打印离线规划，不调用 MoveIt/不发控制；allow_motion=false 时自动生效(plan_only 除外)'),
        DeclareLaunchArgument('auto_execute', default_value='false'),
        DeclareLaunchArgument('can_port', default_value='can0'),
        DeclareLaunchArgument('speed_percent', default_value='15',
                              description='MoveIt 轨迹速度/加速度缩放百分比（限速在这里）'),
        DeclareLaunchArgument('firmware_speed_percent', default_value='',
                              description='固件内部速度上限百分比；空=与 speed_percent 相同（已验证的平滑行为）'),
        DeclareLaunchArgument('camera_name', default_value='grasp2_camera'),
        DeclareLaunchArgument('grasp_profile', default_value='standard',
                              description='standard=普通抓取；fingertip=指尖抓瓶盖参数档'),
        DeclareLaunchArgument('target_classes', default_value='',
                              description='只识别这些 YOLO 类名，逗号分隔；空=全部类别'),
        DeclareLaunchArgument('yolo_model', default_value=''),
        DeclareLaunchArgument('hand_eye_file', default_value=''),
        DeclareLaunchArgument('graspnet_weights', default_value=''),
        DeclareLaunchArgument('use_graspnet', default_value='',
                              description='true=YOLO+GraspNet；false=关闭GraspNet，仅YOLO几何抓取；空=用YAML'),
    ]
    return LaunchDescription(args + [OpaqueFunction(function=setup_nodes)])
