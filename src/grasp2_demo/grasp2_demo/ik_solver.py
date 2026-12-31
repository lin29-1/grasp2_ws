# -*- coding: utf-8 -*-
"""Piper 6-DoF 关节 IK：解析全分支优先 + 数值优化兜底。

为什么不用固件笛卡尔 move_p / move_l？
  1. 夹爪朝下时欧拉角 yaw 落在 ±180° 边界，固件插值不做角度 unwrap，
     10° 的短变化可能被走成 350°；
  2. 零位附近固件 IK 容易报 arm_status=4；
  3. 解与路径不可在本地验收，无法保证关节限位。

本模块的 FK 直接调用 pyAgxArm 的 Modified-DH 表，与机械臂驱动反馈同源。
IK 流程：
  1. 利用 Piper 的球腕结构做闭式全分支求解（最多 8 组）；
  2. 先按软限位过滤，再用同源 FK 验收位置/姿态误差；
  3. 从所有合格分支中按"精度 + 离上一解近 + 远离限位"择优；
  4. 闭式无解时用 scipy 约束最小二乘、多初值兜底。

所有运动最终都通过 ``/grasp2/control/move_j`` 下发，避免固件笛卡尔问题。
"""
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# 延迟导入：调用方应先 import paths 设置 sys.path，或由 setup.bash 导出 PYTHONPATH。
from pyAgxArm.utiles.mdh_kinematics import fk_from_mdh, get_mdh

# Piper 官方硬限位（弧度）：
# J1 ±150°, J2 [0,180°], J3 [-170°,0°], J4 ±100°, J5 ±70°, J6 ±170°
_HARD_LO = np.array([-2.617994, 0.0, -2.967060, -1.745330, -1.221730, -2.967060])
_HARD_HI = np.array([2.617994, 3.141593, 0.0, 1.745330, 1.221730, 2.967060])

# 软限位：每个方向向内收 2°，避免关节解贴在硬限位上被固件拒绝。
_LIMIT_MARGIN_RAD = math.radians(2.0)
JLO = _HARD_LO + _LIMIT_MARGIN_RAD
JHI = _HARD_HI - _LIMIT_MARGIN_RAD

_MDH = get_mdh('piper')

# 球腕几何常量（全部由 MDH 推导，不硬编码数）
_D1 = _MDH[0][0]
_L2 = _MDH[2][1]
_A4 = _MDH[3][1]
_L3 = _MDH[3][0]
_D6 = _MDH[5][0]
_OFF2 = _MDH[1][3]
_OFF3 = _MDH[2][3]
_CEQ = math.hypot(_A4, _L3)
_GAM = math.atan2(_A4, _L3)


def _structure_ok(mdh) -> bool:
    """确认 MDH 是 Piper 这一代“肩相交 + 肘平行 + 球腕”结构。"""
    alphas = [m[2] for m in mdh]
    want = [0.0, -math.pi / 2, 0.0, math.pi / 2, -math.pi / 2, math.pi / 2]
    if any(abs(a - w) > 1e-9 for a, w in zip(alphas, want)):
        return False
    zero_positions = [(1, 0), (1, 1), (2, 0), (4, 0), (4, 1), (5, 1)]
    return all(abs(mdh[i][j]) < 1e-12 for i, j in zero_positions)


_ANALYTIC_OK = _structure_ok(_MDH)

# 说明：Piper 各关节限位是 [-170°,170°] 这类连续区间，不能像圆周角那样
# 跨 ±180° 取最短差值；因此 near_weight 直接用 |q - q_prev|，不 wrap。
# 同路径量级下的平局偏好，不压过“离上一解近”。
_LIM_MARGIN = 0.10
_LIM_EPS = 0.06
_WRIST_EPS = 0.02


def _wrap(a):
    """关节角/角度规范到 [-pi, pi)。"""
    return (np.asarray(a, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi


def _rx(a: float) -> np.ndarray:
    """绕 X 轴旋转 angle 弧度的 3x3 矩阵。"""
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _ry(a: float) -> np.ndarray:
    """绕 Y 轴旋转 angle 弧度的 3x3 矩阵。"""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rz(a: float) -> np.ndarray:
    """绕 Z 轴旋转 angle 弧度的 3x3 矩阵。"""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def fk_matrix(q) -> np.ndarray:
    """关节角（弧度，6）-> Piper 法兰 4x4 齐次矩阵。"""
    out = fk_from_mdh(_MDH, [float(v) for v in q])
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler('xyz', out[3:]).as_matrix()
    T[:3, 3] = out[:3]
    return T


def joint_limit_ok(q) -> bool:
    """是否严格位于软限位内。"""
    q = np.asarray(q, dtype=np.float64)
    return bool(np.all(q >= JLO) and np.all(q <= JHI))


def ik_branches(T_des: np.ndarray, start=None):
    """闭式枚举球腕 IK 全部分支（最多 8 组，未做限位过滤与 FK 验收）。

    腕心 W = p - d6 * R[:,2] 只由前三个关节决定；对每个肩/肘分支算出
    R3，再由 M = R3^T R 解出两组腕翻转（J4/J5/J6）。
    """
    if not _ANALYTIC_OK:
        return []
    if start is None:
        start = np.zeros(6)
    p, R = np.asarray(T_des[:3, 3]), np.asarray(T_des[:3, :3])
    W = p - _D6 * R[:, 2]
    rh = math.hypot(W[0], W[1])
    h = W[2] - _D1

    if rh < 1e-9:
        shoulders = [(float(start[0]), 0.0)]
    else:
        az = math.atan2(W[1], W[0])
        shoulders = [(az, rh), (float(_wrap(az + math.pi)), -rh)]

    out = []
    for q1, r in shoulders:
        rho = math.hypot(r, h)
        if rho < 1e-9:
            continue
        k = (r * r + h * h + _CEQ * _CEQ - _L2 * _L2) / (2.0 * _CEQ)
        c = k / rho
        if abs(c) > 1.0 + 1e-9:
            continue
        eta = math.atan2(r, h)
        ac = math.acos(float(np.clip(c, -1.0, 1.0)))
        for elbow_sign in (1.0, -1.0):
            beta = eta + elbow_sign * ac
            cb, sb = math.cos(beta), math.sin(beta)
            th2 = math.atan2(-(h - _CEQ * cb), r - _CEQ * sb)
            th3 = beta - _GAM - th2
            q2 = float(_wrap(th2 - _OFF2))
            q3 = float(_wrap(th3 - _OFF3))
            R3 = _rz(q1) @ _rx(-math.pi / 2.0) @ _rz(th2 + th3)
            M = R3.T @ R
            den = math.hypot(M[0, 2], M[2, 2])
            if den > 1e-7:
                q4_base = math.atan2(M[2, 2], M[0, 2])
            else:
                q4_base = float(start[3])       # 腕奇异时固定 J4 避免无解
            for q4 in (q4_base, float(_wrap(q4_base + math.pi))):
                N = _ry(q4) @ M
                q5 = math.atan2(N[0, 2], -N[1, 2])
                q6 = math.atan2(N[2, 0], N[2, 1])
                out.append(_wrap(np.array([q1, q2, q3, q4, q5, q6], dtype=np.float64)))

    # 奇异点会让两分支重合，去重避免无意义重复 FK 校验。
    uniq = []
    for q in out:
        if not any(np.max(np.abs(_wrap(q - u))) < 1e-6 for u in uniq):
            uniq.append(q)
    return uniq


def _solve_numerical(T_des, start, pos_tol, ang_tol_deg, max_nfev, near_weight):
    """闭式无解时的带边界最小二乘兜底。"""
    des_xyz, des_R = T_des[:3, 3], T_des[:3, :3]
    yaw0 = float(np.arctan2(des_xyz[1], des_xyz[0]))
    seeds = [
        np.asarray(start, dtype=np.float64),
        np.array([yaw0, math.radians(60), math.radians(-60), 0.0, math.radians(60), 0.0]),
        np.array([yaw0, math.radians(90), math.radians(-70), 0.0, math.radians(65), 0.0]),
        np.array([yaw0, math.radians(120), math.radians(-77), 0.0, math.radians(51), 0.0]),
    ]

    def residual(q):
        """数值 IK 残差：位置(mm)/姿态(rad) 加权，并轻度惩罚腕关节。"""
        T = fk_matrix(q)
        rv = Rotation.from_matrix(des_R.T @ T[:3, :3]).as_rotvec()
        return np.concatenate([
            (T[:3, 3] - des_xyz) * 1000.0,
            rv * 60.0,
            [q[3] * 0.5, q[5] * 0.5],
        ])

    best = None
    for q0 in seeds:
        q0 = np.clip(q0, JLO, JHI)
        r = least_squares(residual, q0, bounds=(JLO, JHI), max_nfev=max_nfev)
        T = fk_matrix(r.x)
        perr = float(np.linalg.norm(T[:3, 3] - des_xyz))
        aerr = float(np.linalg.norm(
            Rotation.from_matrix(des_R.T @ T[:3, :3]).as_rotvec()))
        if perr > pos_tol or aerr > math.radians(ang_tol_deg):
            continue
        cost = perr * 1000.0 + aerr * 60.0
        if near_weight > 0:
            cost += near_weight * float(np.linalg.norm(r.x - np.asarray(start)))
        if best is None or cost < best[0]:
            best = (cost, r.x)
    return None if best is None else best[1]


def solve_ik(T_des, start, pos_tol=0.008, ang_tol_deg=3.0,
             max_nfev=300, near_weight=0.0, allow_numerical=True):
    """求 Piper 法兰到达 T_des 的 6 关节解（弧度）；无合格解返回 None。

    参数:
        T_des:          法兰目标 4x4（注意不是 TCP/抓取中心）
        start:          上一关节解/当前关节角，用于连续性与多初值
        pos_tol:        位置验收容差（米）
        ang_tol_deg:    姿态验收容差（度）
        near_weight:    >0 时偏好离 start 更近的关节分支，避免关节路径甩臂
        allow_numerical: False 时只返回解析闭式解（视觉可达性筛选使用，耗时~ms）；
                         执行端保持 True，奇异/边界目标仍可用数值优化兜底
    """
    start = np.asarray(start, dtype=np.float64)
    ang_tol = math.radians(float(ang_tol_deg))
    best = None

    for q in ik_branches(T_des, start):
        if not joint_limit_ok(q):
            continue
        T = fk_matrix(q)                  # 与驱动同源 FK 验收，防公式约定偏差
        perr = float(np.linalg.norm(T[:3, 3] - T_des[:3, 3]))
        aerr = float(np.linalg.norm(
            Rotation.from_matrix(T_des[:3, :3].T @ T[:3, :3]).as_rotvec()))
        if perr > pos_tol or aerr > ang_tol:
            continue

        cost = perr * 1000.0 + aerr * 60.0
        if near_weight > 0:
            cost += near_weight * float(np.linalg.norm(q - start))

        margin = np.minimum(q - JLO, JHI - q)
        limit_penalty = float(
            np.sum(np.maximum(0.0, 1.0 - margin / _LIM_MARGIN) ** 2)) / 6.0
        wrist_penalty = float(q[3] ** 2 + q[5] ** 2) / (
            2.0 * math.radians(170.0) ** 2)
        cost += _LIM_EPS * limit_penalty + _WRIST_EPS * wrist_penalty
        if best is None or cost < best[0]:
            best = (cost, q)

    if best is not None:
        return best[1]
    if not allow_numerical:
        return None
    return _solve_numerical(T_des, start, pos_tol, ang_tol_deg, max_nfev, near_weight)
