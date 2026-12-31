# -*- coding: utf-8 -*-
"""轻量点云与夹爪几何工具（不依赖 GraspNet / PyTorch）。

vision_node 在 `use_graspnet=false` 时，点云处理只依赖本模块：用 YOLO 分割掩码和
对齐深度图直接生成相机系点云，再交给 PCA 正上方抓取逻辑，不加载
GraspNet 权重和 CUDA 点云算子。
"""
import cv2
import numpy as np


def align_depth_to_color(depth_raw_mm: np.ndarray, K_depth: np.ndarray,
                         K_color: np.ndarray, ex_rot: np.ndarray,
                         ex_trans_mm: np.ndarray, target_hw) -> np.ndarray:
    """软件 D2C 兜底：把未对齐深度（毫米）投影到彩色分辨率。

    仅当官方驱动未开启 depth_registration 时使用。ex_trans_mm 是
    depth→color 光学系平移，单位毫米（与 orbbec_camera_msgs/Extrinsics 一致）。
    """
    H, W = int(target_hw[0]), int(target_hw[1])
    hd, wd = depth_raw_mm.shape[:2]
    z = depth_raw_mm.astype(np.float64) / 1000.0
    valid = z > 0
    us, vs = np.meshgrid(np.arange(wd), np.arange(hd))
    zd = z[valid]
    P = np.stack([
        (us[valid] - K_depth[0, 2]) * zd / K_depth[0, 0],
        (vs[valid] - K_depth[1, 2]) * zd / K_depth[1, 1],
        zd,
    ], axis=-1)
    P = P @ np.asarray(ex_rot, dtype=np.float64).T + \
        np.asarray(ex_trans_mm, dtype=np.float64) / 1000.0
    uc = np.round(K_color[0, 0] * P[:, 0] / P[:, 2] + K_color[0, 2]).astype(int)
    vc = np.round(K_color[1, 1] * P[:, 1] / P[:, 2] + K_color[1, 2]).astype(int)
    ok = (uc >= 0) & (uc < W) & (vc >= 0) & (vc < H) & (P[:, 2] > 0)
    uc, vc, zc = uc[ok], vc[ok], P[ok, 2]
    order = np.argsort(-zc)                 # 同像素保留最近点（z-buffer）
    aligned = np.zeros((H, W), dtype=np.float32)
    aligned[vc[order], uc[order]] = (zc[order] * 1000.0).astype(np.float32)
    return aligned


def cloud_from_depth(depth_mm: np.ndarray, K: np.ndarray, mask=None,
                     min_depth_m: float = 0.05,
                     max_depth_m: float = 2.0) -> np.ndarray:
    """毫米深度图 -> 相机光学系点云 (N,3)，可选只保留 mask 内的点。

    与 GraspNet 的 create_point_cloud_from_depth_image 使用相同的针孔投影
    公式，但不依赖 GraspNet/PyTorch，适合纯 YOLO 几何抓取模式。
    """
    depth_m = np.asarray(depth_mm, dtype=np.float64) / 1000.0
    valid = np.isfinite(depth_m) & (depth_m > float(min_depth_m)) & \
        (depth_m < float(max_depth_m))
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape[:2] != depth_m.shape[:2]:
            m = cv2.resize(m.astype(np.uint8), (depth_m.shape[1], depth_m.shape[0]),
                           interpolation=cv2.INTER_NEAREST).astype(bool)
        valid &= m
    vs, us = np.nonzero(valid)
    z = depth_m[valid]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    if fx <= 1e-9 or fy <= 1e-9 or len(z) == 0:
        return np.empty((0, 3), dtype=np.float32)
    x = (us.astype(np.float64) - cx) * z / fx
    y = (vs.astype(np.float64) - cy) * z / fy
    return np.stack([x, y, z], axis=1).astype(np.float32)


def gripper_local_rects(width: float, depth: float):
    """夹爪俯视 4 个矩形（局部抓取系，米）: 左指/右指/掌底/尾杆。

    局部系 x=接近方向、y=开合方向；常量与 graspnetAPI 可视化一致。
    """
    fw, tail, db = 0.004, 0.04, 0.02
    w, d = float(width), float(depth)
    return [
        [(-(db + fw), -w / 2 - fw), (d, -w / 2 - fw), (d, -w / 2), (-(db + fw), -w / 2)],
        [(-(db + fw), w / 2), (d, w / 2), (d, w / 2 + fw), (-(db + fw), w / 2 + fw)],
        [(-(fw + db), -w / 2), (-db, -w / 2), (-db, w / 2), (-(fw + db), w / 2)],
        [(-(tail + fw + db), -fw / 2), (-(fw + db), -fw / 2),
         (-(fw + db), fw / 2), (-(tail + fw + db), fw / 2)],
    ]


def draw_gripper_rects(vis: np.ndarray, grasp, K: np.ndarray,
                       color, thickness: int = 3) -> np.ndarray:
    """把抓取矩形投影到 BGR 图上（原地修改并返回）。"""
    H, W = vis.shape[:2]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    R, t = grasp.rotation_matrix, grasp.translation
    zt = 0.002

    def proj(p):
        """把相机系 3D 点投影为像素坐标；在相机后方或远离画面时返回 None。"""
        if p[2] <= 1e-6:
            return None
        u = int(fx * p[0] / p[2] + cx)
        v = int(fy * p[1] / p[2] + cy)
        return (u, v) if (-W <= u < 2 * W and -H <= v < 2 * H) else None

    for rect in gripper_local_rects(grasp.width, grasp.depth):
        pts = [proj(R @ np.array([x, y, zt]) + t) for x, y in rect]
        if any(p is None for p in pts):
            continue
        for a, b in zip(pts, pts[1:] + pts[:1]):
            cv2.line(vis, a, b, color, thickness, cv2.LINE_AA)
    return vis
