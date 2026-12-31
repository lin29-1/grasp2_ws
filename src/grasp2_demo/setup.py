# -*- coding: utf-8 -*-
"""grasp2_demo 包的 setuptools 安装配置。

将 ROS 2 launch/config/rviz 资源安装到 share/grasp2_demo，并注册四个可执行入口：
vision_node、arm_node、moveit_bridge、gripper_node。
"""
from glob import glob

from setuptools import find_packages, setup

PACKAGE_NAME = 'grasp2_demo'

setup(
    name=PACKAGE_NAME,
    version='1.0.0',
    # 只打包实际 Python 源码；测试目录不随运行包安装。
    packages=find_packages(exclude=['test']),
    data_files=[
        # ament 索引资源与 package.xml 是 ROS 2 包发现所必需的文件。
        ('share/ament_index/resource_index/packages', ['resource/' + PACKAGE_NAME]),
        ('share/' + PACKAGE_NAME, ['package.xml']),
        # launch、参数 YAML、RViz 配置随包安装，运行时由 ament_index 定位。
        ('share/' + PACKAGE_NAME + '/launch', glob('launch/*.launch.py')),
        ('share/' + PACKAGE_NAME + '/config', glob('config/*.yaml')),
        ('share/' + PACKAGE_NAME + '/rviz', glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='mind',
    maintainer_email='mind@example.com',
    description='YOLO + GraspNet + MoveIt 2 + Piper minimal grasp demo',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            # ros2 run grasp2_demo <name> 对应的四个节点入口。
            'vision_node = grasp2_demo.vision_node:main',
            'arm_node = grasp2_demo.arm_node:main',
            'moveit_bridge = grasp2_demo.moveit_bridge:main',
            'gripper_node = grasp2_demo.gripper_node:main',
        ],
    },
)
