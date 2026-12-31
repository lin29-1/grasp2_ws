# -*- coding: utf-8 -*-
"""grasp2 定制的 MoveIt move_group 启动。

复用 agx_arm_moveit 的 URDF/SRDF/OMPL 配置，并做以下必要调整：
  1. 关闭点云 octomap 自建图：眼在手上相机无法区分夹爪/桌面/自身，
     碰撞场景由 arm_node 注入精确的桌面盒与物体盒；
  2. 控制器只保留 arm_controller：夹爪仍由 gripper_node 流式控制，
     arm_controller 由 grasp2_demo/moveit_bridge 提供 FollowJointTrajectory；
  3. 放宽轨迹执行看门狗：moveit_bridge 在轨迹末端还会等待真实关节收敛。
"""
import sys
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _as_bool(text: str) -> bool:
    """把 launch 参数字符串解析为布尔值。"""
    return str(text).strip().lower() in ('1', 'true', 'yes', 'on')


def _launch(context):
    """生成裁剪后的 move_group 节点：关闭 octomap、移除夹爪控制器并放宽看门狗。"""
    agx_launch = Path(get_package_share_directory('agx_arm_moveit')) / 'launch'
    sys.path.insert(0, str(agx_launch))
    from _moveit_config_builder import build_moveit_config  # noqa: E402

    moveit_config = build_moveit_config(context)
    cfg = moveit_config.to_dict()

    # 1) 不使用传感器/octomap；碰撞场景由执行节点精准下发。
    for key in ('sensors', 'sensors_3d', 'point_cloud_sensor', 'sense_3d'):
        cfg.pop(key, None)

    # 2) 只保留机械臂控制器，避免 MoveIt 等待不存在的夹爪 FollowJointTrajectory。
    sim = cfg.get('moveit_simple_controller_manager')
    if isinstance(sim, dict):
        names = [n for n in sim.get('controller_names', [])
                 if n != 'gripper_controller']
        if names:
            sim['controller_names'] = names
        sim.pop('gripper_controller', None)

    # 3) 给本机 planning group `arm` 指定可用的 OMPL 规划器，
    #    避免 move_group 每次规划都回退默认配置并打印警告。
    ompl = cfg.setdefault('ompl', {})
    arm_cfg = ompl.setdefault('arm', {})
    arm_cfg['planner_configs'] = [
        'RRTConnect', 'RRTstar', 'PRMstar', 'RRT', 'PRM',
    ]
    arm_cfg['default_planner_config'] = 'RRTConnect'

    # 4) 轨迹执行看门狗放宽：bridge 末端收敛等待可能超过原始轨迹时长。
    te = cfg.setdefault('trajectory_execution', {})
    te['allowed_execution_duration_scaling'] = float(
        LaunchConfiguration('exec_duration_scaling').perform(context))
    te['allowed_goal_duration_margin'] = float(
        LaunchConfiguration('exec_goal_margin').perform(context))
    te['allowed_start_tolerance'] = float(
        LaunchConfiguration('exec_start_tolerance').perform(context))

    namespace = LaunchConfiguration('namespace').perform(context)
    follow = _as_bool(LaunchConfiguration('follow').perform(context))
    js_topic = (LaunchConfiguration('feedback_topic').perform(context) if follow
                else LaunchConfiguration('control_topic').perform(context))
    allow_exec = _as_bool(
        LaunchConfiguration('allow_trajectory_execution').perform(context))

    node = Node(
        package='moveit_ros_move_group',
        executable='move_group',
        name='move_group',
        namespace=namespace,
        output='screen',
        parameters=[cfg, {
            'publish_robot_description_semantic': True,
            'allow_trajectory_execution': allow_exec,
            'publish_planning_scene': True,
            'publish_geometry_updates': True,
            'publish_state_updates': True,
            'publish_transforms_updates': True,
            'monitor_dynamics': False,
        }],
        remappings=[('joint_states', js_topic)],
    )
    return [node]


def generate_launch_description():
    """声明 move_group 启动参数并返回 LaunchDescription。"""
    return LaunchDescription([
        DeclareLaunchArgument('namespace', default_value='grasp2'),
        DeclareLaunchArgument('arm_type', default_value='piper'),
        DeclareLaunchArgument('effector_type', default_value='agx_gripper'),
        DeclareLaunchArgument('revo2_type', default_value='left'),
        DeclareLaunchArgument(
            'tcp_offset', default_value='[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]'),
        DeclareLaunchArgument('follow', default_value='true'),
        DeclareLaunchArgument('feedback_topic', default_value='feedback/joint_states'),
        DeclareLaunchArgument('control_topic', default_value='control/joint_states'),
        DeclareLaunchArgument('allow_trajectory_execution', default_value='true'),
        DeclareLaunchArgument('exec_duration_scaling', default_value='2.5'),
        DeclareLaunchArgument('exec_goal_margin', default_value='6.0'),
        DeclareLaunchArgument('exec_start_tolerance', default_value='0.02'),
        OpaqueFunction(function=_launch),
    ])
