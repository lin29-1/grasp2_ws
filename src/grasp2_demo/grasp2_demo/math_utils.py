# -*- coding: utf-8 -*-
"""位姿与坐标系变换工具（不依赖 tf2，方便离线单元测试）。

本 demo 只使用两个与抓取有关的核心坐标系：

1. GraspNet 抓取系 ``grasp``（graspnetAPI 约定）
   - X：夹爪接近物体的方向（approach）
   - Y：两指开合方向（opening）
   - Z：X × Y，补成右手系

2. Piper TCP/法兰姿态系 ``tcp``
   - 原点：抓取中心（夹爪两指之间的抓持点）
   - Z：夹爪指向物体的方向，与 GraspNet 的 X 相同
   - Y：两指开合方向，与 GraspNet 的 Y 相同
   - X：Y × Z，补成右手系

所以两个姿态之间只有固定轴映射，没有随物体变化的参数：

    R_grasp_tcp = [[0, 0, 1],
                   [0, 1, 0],
                   [-1, 0, 0]]

``T_base_tcp = T_base_grasp @ R_grasp_tcp``（原点仍是抓取中心）。

Piper 的真实法兰原点比抓取中心沿 TCP 的 -Z 方向后退 d 米
（d 默认 0.105m，位于指尖 0.1425m 与掌底之间）：

    T_base_flange = T_base_tcp @ Trans(0, 0, -d)

这样 ``/grasp2/tcp_pose`` 的语义非常直观：它表示"夹爪两指应该夹在这里、
朝这个方向伸进去"，执行节点再自行换算成法兰的运动学目标。
"""
import math

import numpy as np
from geometry_msgs.msg import Pose, PoseStamped

# GraspNet 抓取系 -> TCP/法兰姿态系（3x3，列 = TCP 各轴在 grasp 系下的坐标）
R_GRASP_TCP = np.array([[0.0, 0.0, 1.0],
                        [0.0, 1.0, 0.0],
                        [-1.0, 0.0, 0.0]], dtype=np.float64)


def orthonormalize(R: np.ndarray) -> np.ndarray:
    """SVD 投影到最近的正交旋转矩阵（det=+1），消除数值漂移。"""
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=np.float64))
    Ro = U @ Vt
    if np.linalg.det(Ro) < 0:
        U[:, -1] *= -1
        Ro = U @ Vt
    return Ro


def quat_to_matrix(q) -> np.ndarray:
    """四元数 (x,y,z,w) -> 3x3 旋转矩阵。"""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q)
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def matrix_to_quat(R: np.ndarray):
    """3x3 旋转矩阵 -> 四元数 (x,y,z,w)，使用 Shepperd 数值稳定算法。"""
    R = orthonormalize(R)
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    return q / np.linalg.norm(q)


def pose_to_matrix(pose: Pose) -> np.ndarray:
    """geometry_msgs/Pose -> 4x4 齐次矩阵。自动归一化四元数并正交化旋转。"""
    T = np.eye(4)
    q = np.array([pose.orientation.x, pose.orientation.y,
                  pose.orientation.z, pose.orientation.w], dtype=np.float64)
    if np.linalg.norm(q) < 1e-9:
        raise ValueError('四元数模长为零，位姿无效')
    T[:3, :3] = orthonormalize(quat_to_matrix(q))
    T[:3, 3] = [pose.position.x, pose.position.y, pose.position.z]
    return T


def matrix_to_pose(T: np.ndarray) -> Pose:
    """4x4 齐次矩阵 -> geometry_msgs/Pose。"""
    p = Pose()
    p.position.x, p.position.y, p.position.z = (float(v) for v in T[:3, 3])
    q = matrix_to_quat(T[:3, :3])
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = (float(v) for v in q)
    return p


def matrix_to_pose_stamped(T: np.ndarray, frame_id: str, stamp) -> PoseStamped:
    """4x4 矩阵 -> PoseStamped。"""
    out = PoseStamped()
    out.header.frame_id = frame_id
    out.header.stamp = stamp
    out.pose = matrix_to_pose(T)
    return out


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """固定轴 xyz 欧拉角（弧度）-> 旋转矩阵: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)。"""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def rot_x(angle: float) -> np.ndarray:
    """绕 X 轴旋转 angle 弧度。"""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def wrap_angle(a: float) -> float:
    """角度规范到 [-pi, pi)。"""
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def rotation_error(R1: np.ndarray, R2: np.ndarray) -> float:
    """两个旋转矩阵之间的测地角（弧度）。"""
    dR = R1.T @ R2
    c = float(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0))
    return math.acos(c)


def yaw_of(T: np.ndarray) -> float:
    """TCP/法兰 X 轴在 base 水平面的方位角（弧度）。"""
    return math.atan2(float(T[1, 0]), float(T[0, 0]))


def approach_tilt_deg(T_tcp: np.ndarray) -> float:
    """TCP +Z（接近方向）与竖直向下 (0,0,-1) 的夹角（度）。

    0°  = 正上方垂直向下抓；
    60° = 斜向下 60° 抓；
    90° = 水平侧抓；
    >90° 表示从物体下方往上穿，通常应拒绝。
    """
    c = float(np.clip(-T_tcp[2, 2], -1.0, 1.0))
    return math.degrees(math.acos(c))


def grasp_frame_from_tcp(T_tcp: np.ndarray) -> np.ndarray:
    """TCP（原点=抓取中心，姿态=法兰）-> GraspNet 抓取系（仅姿态反转）。"""
    T = np.array(T_tcp, dtype=np.float64, copy=True)
    T[:3, :3] = T[:3, :3] @ R_GRASP_TCP.T
    return T


def tcp_from_grasp(T_grasp: np.ndarray) -> np.ndarray:
    """GraspNet 抓取系 -> TCP（原点不变，姿态轴对齐）。"""
    T = np.array(T_grasp, dtype=np.float64, copy=True)
    T[:3, :3] = T[:3, :3] @ R_GRASP_TCP
    return T


def flange_from_tcp(T_tcp: np.ndarray, tcp_offset_z_m: float) -> np.ndarray:
    """抓取中心 TCP -> Piper 法兰位姿。

    TCP 在法兰 +Z 方向 ``tcp_offset_z_m`` 米处，二者姿态相同。
    因此法兰在 TCP 系的坐标是 (0, 0, -d)。
    """
    T_tcp_flange = np.eye(4)
    T_tcp_flange[2, 3] = -float(tcp_offset_z_m)
    return np.asarray(T_tcp, dtype=np.float64) @ T_tcp_flange


def tcp_from_flange(T_flange: np.ndarray, tcp_offset_z_m: float) -> np.ndarray:
    """Piper 法兰位姿 -> 抓取中心 TCP。"""
    T_flange_tcp = np.eye(4)
    T_flange_tcp[2, 3] = float(tcp_offset_z_m)
    return np.asarray(T_flange, dtype=np.float64) @ T_flange_tcp
