# -*- coding: utf-8 -*-
"""工作空间资源路径定位。

节点安装后位于 ``<ws>/install/...``；这个模块会向上寻找同时包含
``models/`` 与 ``weights/`` 的目录，作为工作空间根 ``GRASP2_WS``。
这样复制工作空间或换目录名后无需修改任何绝对路径。
"""
import os
import sys
from pathlib import Path


def find_workspace() -> Path:
    """返回 grasp2_ws 根目录（优先环境变量 GRASP2_WS）。"""
    env = os.environ.get('GRASP2_WS', '').strip()
    if env:
        p = Path(env).expanduser().resolve()
        if (p / 'models').is_dir() and (p / 'weights').is_dir():
            return p

    here = Path(__file__).resolve()
    for p in (here, *here.parents):
        if (p / 'models').is_dir() and (p / 'weights').is_dir():
            return p

    for p in (Path.cwd().resolve(), *Path.cwd().resolve().parents):
        if (p / 'models').is_dir() and (p / 'weights').is_dir():
            return p

    raise RuntimeError(
        '找不到 grasp2_ws 根目录：请先 source <ws>/setup.bash，'
        '确保 models/ 与 weights/ 位于工作空间根目录')

# 把随工作空间携带的 Piper SDK 放进 sys.path（即使没有 source setup.bash 也能 import）。
_SDK_PATH = str(find_workspace() / 'third_party' / 'pyAgxArm')
if _SDK_PATH not in sys.path:
    sys.path.insert(0, _SDK_PATH)

WS = find_workspace()
