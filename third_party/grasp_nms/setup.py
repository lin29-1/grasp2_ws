# -*- coding: utf-8 -*-
"""grasp_nms 纯 numpy 兼容垫片的打包配置。"""
from setuptools import setup

setup(
    name='grasp_nms',
    version='1.0.0',
    py_modules=[],
    # 把当前目录直接映射为 grasp_nms 包，便于 setup_deps.sh 用 PYTHONPATH 引用。
    packages=['grasp_nms'],
    package_dir={'grasp_nms': '.'},
    description='纯 numpy 的 GraspNet NMS 垫片（官方 CUDA 包仓库已失效）',
)
