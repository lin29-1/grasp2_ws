# -*- coding: utf-8 -*-
"""
=============================================================================
grasp_nms 兼容垫片（纯 numpy CPU 实现）
=============================================================================

【背景】
    graspnetAPI 1.2.11 的 GraspGroup.nms() 依赖 grasp_nms 包（GraspNet 官方
    的 CUDA NMS 扩展）。该包仓库已不可公开访问，且需要针对 PyTorch 2.x
    重新移植编译。本垫片用纯 numpy 实现语义等价的 nms_grasp()，让
    graspnetAPI 及 graspnet-baseline 原版 demo/test 的 gg.nms() 直接可用。

【算法（与官方 CUDA 版语义一致）】
    贪心 NMS：按 score 降序遍历抓取；保留当前最高分抓取，并抑制所有
    满足以下两个条件的其余抓取：
      1) 抓取中心平移距离 < translation_thresh（默认 0.03m = 3cm）
      2) 姿态旋转测地角距离 < rotation_thresh（默认 30°）
    旋转测地角: arccos((trace(R_i^T R_j) - 1) / 2)，即两个旋转矩阵之间
    的最小旋转角，与 graspnetAPI 文档的 rotation_thresh 含义一致。

【性能】
    候选抓取通常数千个，保留数百个；每轮抑制用向量化运算，
    总耗时 ~0.1s 量级，对单帧抓取检测完全够用。

【接口】
    nms_grasp(grasp_group_array, translation_thresh, rotation_thresh)
        输入/输出均为 (N,17) 的 GraspGroup 数组，
        17 维格式: [score, width, height, depth, rot(9), trans(3), obj_id]
=============================================================================
"""

import numpy as np

__all__ = ['nms_grasp']


def nms_grasp(grasp_group_array, translation_thresh=0.03,
              rotation_thresh=30.0 / 180.0 * np.pi):
    """对 GraspGroup 数组做贪心非极大值抑制（纯 numpy 实现）。

    参数:
        grasp_group_array:  (N,17) float 数组
        translation_thresh: 平移抑制阈值（米）
        rotation_thresh:    旋转抑制阈值（弧度）
    返回:
        (K,17) 保留下来的抓取，按分数降序
    """
    arr = np.asarray(grasp_group_array, dtype=np.float64)
    if len(arr) == 0:
        return arr.reshape(0, 17).astype(np.float32)

    scores = arr[:, 0]
    translations = arr[:, 13:16]
    rotations = arr[:, 4:13].reshape(-1, 3, 3)

    # 按分数降序的处理顺序
    order = np.argsort(-scores)
    suppressed = np.zeros(len(arr), dtype=bool)
    keep = []

    for i in order:
        if suppressed[i]:
            continue
        keep.append(i)

        # --- 向量化计算其余抓取与当前抓取的平移/旋转距离 ---
        dt = np.linalg.norm(translations - translations[i], axis=1)

        # R_rel[j] = R_j^T @ R_i；测地角 = arccos((trace-1)/2)
        r_rel = np.einsum('nab,bc->nac', rotations.transpose(0, 2, 1), rotations[i])
        tr = np.trace(r_rel, axis1=1, axis2=2)
        cos_angle = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
        drot = np.arccos(cos_angle)

        # 平移与旋转同时足够接近 → 视为冗余抓取，抑制
        suppressed |= (dt < translation_thresh) & (drot < rotation_thresh)

    return arr[keep].astype(np.float32)
