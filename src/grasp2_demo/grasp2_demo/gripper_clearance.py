# -*- coding: utf-8 -*-
"""夹爪真实碰撞网格的最低点计算（用于防顶桌/防穿桌）。

仅用一个指尖中心点和 finger_half_span 估算最低点时，倾斜抓取会漏掉指爪
横截面带来的 3~9mm 下沉，甚至可能漏掉腕部朝向带来更大的误差。本模块直接
读取 agx_arm_description 中的夹爪二进制 STL，取凸包顶点后在当前法兰位姿下
做支撑函数，得到与 MoveIt 碰撞网格一致的最低 Z。
"""
import math
import struct
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def _binary_stl_vertices(path: Path) -> np.ndarray:
    """解析二进制 STL 文件并返回全部三角面顶点 (N*3, 3)。"""
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError(f'STL 文件过短: {path}')
    n = struct.unpack_from('<I', data, 80)[0]
    if len(data) < 84 + 50 * n:
        raise ValueError(f'非二进制 STL 或文件损坏: {path}')
    dtype = np.dtype([
        ('normal', '<f4', (3,)),
        ('vertices', '<f4', (3, 3)),
        ('attr', '<u2'),
    ])
    arr = np.frombuffer(data, dtype=dtype, count=n, offset=84)
    return arr['vertices'].reshape(-1, 3).astype(np.float64)


def _hull_vertices(path: Path) -> np.ndarray:
    """返回 STL 顶点的凸包顶点集，用于支撑函数最小 Z 计算。"""
    verts = _binary_stl_vertices(path)
    return verts[ConvexHull(verts).vertices]


class GripperClearanceModel:
    """加载夹爪三个碰撞网格，计算给定法兰位姿下的最低碰撞点 Z。"""

    def __init__(self, mesh_dir=None):
        """加载夹爪底座与两指 STL 凸包，并按 URDF 关节偏移摆到法兰系。"""
        if mesh_dir is None:
            from ament_index_python.packages import get_package_share_directory
            mesh_dir = (Path(get_package_share_directory('agx_arm_description'))
                        / 'agx_arm_urdf' / 'agx_gripper' / 'meshes')
        mesh_dir = Path(mesh_dir)

        base = _hull_vertices(mesh_dir / 'gripper_base.stl')
        f1 = _hull_vertices(mesh_dir / 'gripper_link1.stl')
        f2 = _hull_vertices(mesh_dir / 'gripper_link2.stl')

        # 与 piper_with_gripper_description.xacro 保持一致：
        # flange -> gripper_base +4.5mm；指爪关节位于 +142.5mm。
        self._base = base + np.array([0.0, 0.0, 0.0045])
        r1 = Rotation.from_euler('xyz', [math.pi / 2, 0.0, 0.0]).as_matrix()
        r2 = Rotation.from_euler('xyz', [math.pi / 2, 0.0, -math.pi]).as_matrix()
        self._finger1 = (r1 @ f1.T).T + np.array([0.0, 0.0, 0.1425])
        self._finger2 = (r2 @ f2.T).T + np.array([0.0, 0.0, 0.1425])

    def lowest_z(self, T_flange: np.ndarray, width: float = 0.10) -> float:
        """返回 gripper_base + 两指在 T_flange 下最低碰撞点的高度（米）。"""
        R = np.asarray(T_flange, dtype=np.float64)[:3, :3]
        pz = float(T_flange[2, 3])
        row = R[2, :]

        # width 为 gripper 主关节开度（0~0.1m）；两指沿 base ±Y 各移动 0.5*width。
        half_w = max(0.0, float(width)) * 0.5
        z_base = float(np.min(self._base @ row)) + pz
        z_f1 = float(np.min(self._finger1 @ row)) + pz - row[1] * half_w
        z_f2 = float(np.min(self._finger2 @ row)) + pz + row[1] * half_w
        return min(z_base, z_f1, z_f2)


def lowest_gripper_z(T_flange: np.ndarray, width: float = 0.10):
    """便捷函数：加载失败时返回 None，由调用方回退到保守解析模型。"""
    try:
        return GripperClearanceModel().lowest_z(T_flange, width)
    except Exception:
        return None
