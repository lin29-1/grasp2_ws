#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""离线自检：不需要机械臂运动，也不会发布任何控制命令。

检查内容：
  1. 模型/权重/标定文件存在且格式正确；
  2. Piper FK/IK 随机往返 + 关节软限位；
  3. 默认 place_pose 与典型垂直/倾斜抓取能否规划（端点解析 IK，MoveIt 实际路径需 plan_only 验证）；
  4. 执行节点 _build_plan 是否能生成完整动作序列（纯离线调用）；
  5. --vision: 用 test_data/rgbd_00.npz 完整跑 YOLO + GraspNet + 手眼变换。

用法（先 source setup.bash）:
  python3 scripts/selftest.py
  python3 scripts/selftest.py --vision
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

WS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WS / 'src' / 'grasp2_demo'))
sys.path.insert(0, str(WS / 'third_party' / 'pyAgxArm'))

from grasp2_demo.ik_solver import JHI, JLO, fk_matrix, joint_limit_ok, solve_ik  # noqa: E402
from grasp2_demo.math_utils import (  # noqa: E402
    approach_tilt_deg,
    flange_from_tcp,
    rpy_to_matrix,
    tcp_from_grasp,
    wrap_angle,
    yaw_of,
)
from grasp2_demo.vision_node import load_hand_eye  # noqa: E402


def check_assets():
    """检查模型/权重/手眼标定与指尖配置的一致性，以及默认桌面安全几何。"""
    files = [
        WS / 'models' / 'best.pt',
        WS / 'weights' / 'checkpoint-rs.tar',
        WS / 'calib' / 'hand_eye.yaml',
        WS / 'third_party' / 'graspnet-baseline' / 'models' / 'graspnet.py',
        WS / 'third_party' / 'graspnetAPI' / 'graspnetAPI' / '__init__.py',
    ]
    for p in files:
        assert p.is_file(), f'缺少文件: {p}'
    T = load_hand_eye(str(WS / 'calib' / 'hand_eye.yaml'))
    assert T.shape == (4, 4) and abs(np.linalg.det(T[:3, :3]) - 1.0) < 1e-6
    print(f'[OK] 资源完整，手眼标定有效，相机距法兰 {np.linalg.norm(T[:3, 3])*1000:.1f}mm')

    # 默认直达模式与桌面安全几何回归：盒顶必须不低于 table_z，且盒不能罩住底座。
    cfg = yaml.safe_load((WS / 'src' / 'grasp2_demo' / 'config' / 'grasp2.yaml').read_text())
    arm = cfg['/grasp2/arm_node']['ros__parameters']
    assert arm['moveit_direct_grasp'] is True, '默认必须启用纯 MoveIt 直达模式'
    assert float(arm['table_drop']) <= 0.0, 'table_drop<=0：桌面盒顶不得低于 table_z'
    size = [float(v) for v in arm['table_box_size']]
    cx = float(arm['table_box_center_x'])
    x_min = cx - size[0] / 2.0
    assert x_min >= 0.045, f'桌面盒左边界 {x_min:.3f}m 太靠近/覆盖底座'
    assert x_min <= 0.08 and cx + size[0] / 2.0 >= 0.65, '桌面盒未覆盖完整抓取工作区'
    assert float(arm['path_box'][4]) >= float(arm['table_z_m']), 'path_box 不应允许进入桌面以下'
    print(f'[OK] MoveIt 直达与桌面安全配置：x={x_min:.2f}~{cx+size[0]/2:.2f}m，'
          f'盒顶余量 {-float(arm["table_drop"])*1000:.0f}mm')


def check_ik():
    """对随机可达关节角做 FK→IK 往返测试，统计成功率与误差。"""
    rng = np.random.default_rng(7)
    ok = 0
    total = 200
    worst_p = 0.0
    worst_a = 0.0
    for _ in range(total):
        q = rng.uniform(JLO, JHI)
        T = fk_matrix(q)
        # 稍微扰动初值，避免“初值就是答案”的假通过。
        q0 = np.clip(q + rng.uniform(-0.25, 0.25, 6), JLO, JHI)
        sol = solve_ik(T, q0, pos_tol=0.008, ang_tol_deg=3.0, near_weight=3.0)
        if sol is None or not joint_limit_ok(sol):
            continue
        Ts = fk_matrix(sol)
        perr = float(np.linalg.norm(Ts[:3, 3] - T[:3, 3]))
        aerr = float(np.linalg.norm(
            Rotation.from_matrix(T[:3, :3].T @ Ts[:3, :3]).as_rotvec()))
        if perr <= 0.008 and aerr <= math.radians(3.0):
            ok += 1
            worst_p = max(worst_p, perr)
            worst_a = max(worst_a, math.degrees(aerr))
    assert ok >= int(total * 0.95), f'随机 IK 成功率过低: {ok}/{total}'
    print(f'[OK] 随机 IK {ok}/{total}，最差位置 {worst_p*1000:.2f}mm / 姿态 {worst_a:.2f}°')


def _tcp_pose(pos, yaw_deg=0.0, tilt_deg=0.0):
    """构造一个接近方向相对竖直向下偏离 tilt_deg 的 TCP 位姿。"""
    # 先让 TCP +Z 指向 -Z（Ry(pi)），再绕 base Y 轴转开 tilt（0=垂直，90=水平）。
    R = Rotation.from_euler('z', math.radians(yaw_deg)).as_matrix() @ \
        Rotation.from_euler('y', math.pi - math.radians(tilt_deg)).as_matrix()
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = pos
    return T


def check_planning():
    """离线构造执行节点并验证 YOLO 几何、夹爪净空与动作序列规划。"""
    # 延迟 import：只有通过前面 IK 检查后才构造 ROS Node。
    import rclpy
    from grasp2_demo.arm_node import ArmNode
    from grasp2_demo.vision_node import VisionNode
    from types import SimpleNamespace
    assert VisionNode._marker_text({
        'rank': 0, 'class_name': 'red_block', 'source': 'graspnet',
        'grasp': SimpleNamespace(score=0.26), 'eff': 0.15,
    }) == 'GN=0.26'
    assert VisionNode._marker_text({
        'rank': 1, 'class_name': 'test_tube', 'source': 'topdown_fallback',
        'grasp': SimpleNamespace(score=0.10), 'eff': 0.10,
    }) == 'TOP=0.10'
    assert VisionNode._marker_text({'source': 'yolo_geometry'}) == 'YOLO'
    assert VisionNode._score_text({'source': 'yolo_geometry', 'conf': 0.88}) == \
        'YOLO conf=0.88'

    # 纯 YOLO 模式的轻量深度->点云必须不依赖 GraspNet 模块。
    from grasp2_demo.cloud_utils import cloud_from_depth
    K_test = np.array([[100.0, 0.0, 2.0], [0.0, 100.0, 2.0], [0.0, 0.0, 1.0]])
    depth_test = np.full((5, 5), 1000.0, dtype=np.float32)
    mask_test = np.zeros((5, 5), dtype=bool)
    mask_test[2, 2] = True
    pts = cloud_from_depth(depth_test, K_test, mask_test)
    assert pts.shape == (1, 3) and np.allclose(pts[0], [0.0, 0.0, 1.0], atol=1e-6)

    # YOLO 几何朝向：近正方形顶面缺一角 + 噪声时，OBB 必须贴合面方向，
    # 不能像 PCA 那样随机落到 45° 对角线（会夹到物块角上）。
    rng = np.random.default_rng(11)
    u, v = np.meshgrid(np.linspace(-0.02, 0.02, 25),
                       np.linspace(-0.02, 0.02, 25))
    xy = np.stack([u.ravel(), v.ravel()], axis=1)
    ang = math.radians(30.0)
    R_xy = np.array([[math.cos(ang), -math.sin(ang)],
                     [math.sin(ang), math.cos(ang)]])
    xy = xy @ R_xy.T + rng.normal(0.0, 0.001, xy.shape)
    xy = xy[~((xy[:, 0] > 0.012) & (xy[:, 1] > 0.012))]
    center, axes, mode = VisionNode._top_face_axes(xy)
    assert mode == 'obb' and len(axes) == 2, (mode, len(axes))
    errs = [
        abs(((math.degrees(math.atan2(ax[1], ax[0])) - 30.0 + 45.0) % 90.0) - 45.0)
        for ax, _span in axes
    ]
    assert min(errs) < 4.0, f'OBB 边方向未贴合物块面: {errs}'
    assert float(np.linalg.norm(center)) < 0.006, f'OBB 中心偏移过大: {center}'
    print('[OK] YOLO 几何朝向：OBB 面方向与中心校正自检通过')
    print('[OK] 纯 YOLO 几何模式：掩码点云与状态标签自检通过')

    # 瓶盖（cap_classes，默认 test_tube）：只取顶部高度带 + base 系偏移补偿，
    # 验证“抓盖偏前”可以用 cap_grasp_offset_base 往回调。
    vcfg = yaml.safe_load((WS / 'src' / 'grasp2_demo' / 'config' / 'grasp2.yaml')
                          .read_text(encoding='utf-8'))['/grasp2/vision_node']['ros__parameters']

    class _CapNode:
        T_flange_cam = np.eye(4)
        _top_face_axes = staticmethod(VisionNode._top_face_axes)

        def __init__(self, params):
            self._params = params

        def g(self, name):
            return self._params[name]

        def _current_joints(self):
            return np.radians([0.0, 90.0, -70.0, 0.0, 65.0, 0.0])

        def _in_box(self, xyz, key='ws_box'):
            return True

        def _lowest_finger_tip_z(self, T_flange):
            return 0.0055

    rng_cap = np.random.default_rng(5)
    uu, vv = np.meshgrid(np.linspace(-0.018, 0.018, 40),
                         np.linspace(-0.018, 0.018, 40))
    rr = np.hypot(uu.ravel(), vv.ravel())
    keep = rr <= 0.018
    disc = np.column_stack([0.30 + uu.ravel()[keep], -0.04 + vv.ravel()[keep],
                            0.035 + rng_cap.normal(0.0, 0.0005, int(keep.sum()))])
    ang_cap = rng_cap.uniform(-math.pi / 2, math.pi / 2, 300)
    side = np.column_stack([0.30 + 0.018 * np.cos(ang_cap),
                            -0.04 + 0.018 * np.sin(ang_cap),
                            rng_cap.uniform(0.02, 0.035, 300)])
    cap_cloud = np.vstack([disc, side])
    cap_node = _CapNode(dict(vcfg))
    cap_res = VisionNode._topdown_fallback(
        cap_node, cap_cloud, np.eye(4), False, source='yolo_geometry', is_cap=True)
    assert cap_res is not None, '瓶盖 YOLO 几何抓取不应为空'
    cap_off = np.asarray(vcfg['cap_grasp_offset_base'], dtype=np.float64)
    p_cap = cap_res['T_tcp'][:3, 3]
    assert abs(p_cap[0] - (0.30 + cap_off[0])) < 0.004, f'瓶盖 x 补偿未生效: {p_cap}'
    assert abs(p_cap[1] - (-0.04 + cap_off[1])) < 0.004, f'瓶盖 y 补偿未生效: {p_cap}'

    # 瓶盖中心优先用 2D 掩码质心反投影（黑盖深度稀疏时点云中心会被边缘拉偏）。
    hint = np.array([0.296, -0.034, 0.03])
    cap_res2 = VisionNode._topdown_fallback(
        cap_node, cap_cloud, np.eye(4), False, source='yolo_geometry',
        is_cap=True, center_hint=hint)
    p_cap2 = cap_res2['T_tcp'][:3, 3]
    assert abs(p_cap2[0] - (hint[0] + cap_off[0])) < 1e-6 and \
        abs(p_cap2[1] - (hint[1] + cap_off[1])) < 1e-6, '瓶盖中心未使用 2D 掩码质心'

    # _mask_center_base：中心像素掩码 + 1m 深度、主点对齐 → base 系 (0,0,1)
    K_cap = np.array([[100.0, 0.0, 2.0], [0.0, 100.0, 2.0], [0.0, 0.0, 1.0]])
    mask_cap = np.zeros((5, 5), dtype=bool)
    mask_cap[2, 2] = True
    depth_cap = np.zeros((5, 5), dtype=np.float32)
    depth_cap[2, 2] = 1000.0
    c_cap = VisionNode._mask_center_base(mask_cap, depth_cap, K_cap, np.eye(4))
    assert np.allclose(c_cap, [0.0, 0.0, 1.0], atol=1e-6), c_cap
    print(f'[OK] 瓶盖几何抓取：掩码质心中心 + 顶部高度带 + 偏移补偿 '
          f'off=({cap_off[0]*1000:+.1f},{cap_off[1]*1000:+.1f},{cap_off[2]*1000:+.1f})mm → '
          f'tcp=({p_cap2[0]:+.3f},{p_cap2[1]:+.3f},{p_cap2[2]:+.3f})')

    ready = np.radians([0.0, 90.0, -70.0, 0.0, 65.0, 0.0])
    d_tcp = 0.125

    # 默认 place_pose（TCP）必须从 ready 可达，且竖直向下（pitch=0）。
    import yaml as _yaml
    _cfg = _yaml.safe_load((WS / 'src' / 'grasp2_demo' / 'config' / 'grasp2.yaml')
                           .read_text(encoding='utf-8'))
    v = _cfg['/grasp2/arm_node']['ros__parameters']['place_pose']
    T_place = np.eye(4)
    T_place[:3, :3] = rpy_to_matrix(*[math.radians(a) for a in v[3:]])
    T_place[:3, 3] = v[:3]
    assert abs(float(v[4])) < 1e-6, '默认 place_pose 应竖直向下(pitch=0)'
    q_place = solve_ik(flange_from_tcp(T_place, d_tcp), ready,
                       pos_tol=0.008, ang_tol_deg=3.0, near_weight=3.0)
    assert q_place is not None, '默认 place_pose 不可达'
    print(f'[OK] 默认 place_pose 可达：z={v[2]:.2f}m pitch={v[4]:.0f}°（竖直向下）')

    from grasp2_demo.gripper_clearance import GripperClearanceModel
    gclr = GripperClearanceModel()
    T_top = np.eye(4)
    T_top[:3, :3] = Rotation.from_euler('y', math.pi).as_matrix()
    T_top[2, 3] = 0.1425
    assert abs(gclr.lowest_z(T_top, 0.10)) < 1e-4, '夹爪真实网格最低点模型异常'
    print('[OK] 夹爪 STL 凸包净空模型加载与支撑计算通过')

    rclpy.init()
    node = ArmNode()
    node.joints_fb = ready.copy()
    node.joints_mono = 1.0e30
    try:
        # 放置姿态：保留抓取倾角，但把末端 yaw 锁定到 place_pose 的 yaw（正放）。
        from rclpy.parameter import Parameter
        node.set_parameters([
            Parameter('place_keep_grasp_orientation', Parameter.Type.BOOL, True),
            Parameter('place_lock_yaw', Parameter.Type.BOOL, True),
        ])
        T_grasp_yaw = _tcp_pose([0.30, 0.00, 0.10], yaw_deg=37.0, tilt_deg=25.0)
        T_place_yaw = node._place_tcp_matrix(T_grasp_yaw)
        R_place_pose = rpy_to_matrix(
            *[math.radians(a) for a in node.g('place_pose')[3:]])
        yaw_err = abs(wrap_angle(yaw_of(T_place_yaw) - yaw_of(R_place_pose)))
        tilt_err = abs(approach_tilt_deg(T_place_yaw) - approach_tilt_deg(T_grasp_yaw))
        assert yaw_err < 1e-6, f'放置 yaw 未锁定到 place_pose: 误差 {math.degrees(yaw_err):.2f}°'
        assert tilt_err < 1e-6, f'放置时抓取倾角未保留: 误差 {tilt_err:.4f}°'
        print(f'[OK] 放置姿态：yaw 锁定到 place_pose，保留抓取倾角 '
              f'{approach_tilt_deg(T_grasp_yaw):.1f}°')

        # 解锁 yaw 时应保留抓取原始 yaw（用于对比 place_lock_yaw 的作用）。
        node.set_parameters([Parameter('place_lock_yaw', Parameter.Type.BOOL, False)])
        T_place_free = node._place_tcp_matrix(T_grasp_yaw)
        free_yaw_err = abs(wrap_angle(yaw_of(T_place_free) - yaw_of(T_grasp_yaw)))
        assert free_yaw_err < 1e-6, 'place_lock_yaw=false 时不应改写抓取 yaw'

        # 恢复默认，避免影响后续 _build_plan 用例的放置姿态。
        node.set_parameters([
            Parameter('place_keep_grasp_orientation', Parameter.Type.BOOL, False),
            Parameter('place_lock_yaw', Parameter.Type.BOOL, True),
        ])

        cases = [
            ('垂直顶抓', [0.30, 0.00, 0.10], 0.0, 0.0, 0.05),
            ('斜抓30度', [0.32, 0.05, 0.12], 20.0, 30.0, 0.05),
            ('斜抓60度', [0.30, 0.00, 0.12], 0.0, 60.0, 0.05),
        ]
        ok_cases = 0
        for name, pos, yaw, tilt, width in cases:
            T = _tcp_pose(pos, yaw, tilt)
            node.info = [0.5, width, 0.05, 0.14, 0.01]
            steps, err = node._build_plan(T, width)
            if err is None and steps and steps[-1][0] == 'move':
                direct = node.use_moveit and bool(node.g('moveit_direct_grasp'))
                if direct:
                    # 纯 MoveIt 直达模式：抓取/抬升是位姿目标；放置是
                    # “放置点上方悬停(关节目标) → 竖直笛卡尔下放 → 释放 → 竖直抬起”。
                    moves = [(label, p) for kind, p, label in steps if kind == 'move']
                    pose_moves = [label for label, p in moves if p.get('pose_goal')]
                    cart_moves = [label for label, p in moves if p.get('cartesian')]
                    assert len(pose_moves) >= 2, '直达模式缺少抓取/抬升位姿目标'
                    assert any('放置点上方' in label for label, _ in moves), \
                        '缺少放置点上方悬停步骤'
                    assert any('沿竖直方向下放' in label for label in cart_moves), \
                        '缺少竖直下放(笛卡尔)步骤'
                    assert any('释放后沿竖直方向抬起' in label for label in cart_moves), \
                        '缺少释放后竖直抬起步骤'
                    assert all('pre-grasp' not in label and '下探' not in label
                               for label, _ in moves), \
                        '直达模式不应再生成 pre-grasp/分段下探'
                    ok_cases += 1
                    print(f'[OK] 离线直达规划 {name}: {len(steps)} 步，'
                          f'倾角 {approach_tilt_deg(T):.1f}°，含悬停+竖直下放/抬起')
                else:
                    # 旧分段模式的端点同分支回归检查。
                    moves = [(label, p['q']) for kind, p, label in steps if kind == 'move']
                    max_jump = math.radians(float(node.g('ik_continuity_max_deg')))
                    prev_label, prev_q = 'ready', ready.copy()
                    for label, q in moves:
                        if ('沿接近轴下探' in label or label.startswith('垂直抬起')):
                            jump = float(np.linalg.norm(q - prev_q))
                            assert jump <= max_jump + 1e-6, (
                                f'{name}: {prev_label} → {label} 跨 IK 分支 '
                                f'{math.degrees(jump):.1f}° > {math.degrees(max_jump):.1f}°')
                        prev_label, prev_q = label, q
                    ok_cases += 1
                    print(f'[OK] 离线分段规划 {name}: {len(steps)} 步，'
                          f'倾角 {approach_tilt_deg(T):.1f}°，端点同分支')
            else:
                print(f'[WARN] 离线规划 {name} 未通过: {err}')
        assert ok_cases >= 1, '至少应有一个示例抓取可完成完整规划'
        print(f'[OK] 执行序列规划 {ok_cases}/{len(cases)}')
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def check_vision():
    """用 test_data 中的一帧 RGB-D 跑通 YOLO + GraspNet + 手眼变换链。"""
    import cv2
    from grasp2_demo.graspnet import GraspNetDetector
    from grasp2_demo.image_utils import depth_to_mm
    from grasp2_demo.math_utils import matrix_to_pose, pose_to_matrix
    from geometry_msgs.msg import Pose
    from ultralytics import YOLO

    # live_capture.npz 是由本机 Dabai DC1 只读采集的一帧，包含 color_bgr/
    # depth(毫米)/intrinsic/法兰位姿；rgbd_00.npz 仅作后备。
    live = WS / 'test_data' / 'live_capture.npz'
    data_path = live if live.is_file() else (WS / 'test_data' / 'rgbd_00.npz')
    z = np.load(data_path, allow_pickle=True)
    if 'color_bgr' in z.files:
        color_bgr = z['color_bgr']
    else:
        color_bgr = z['color']
    depth_raw = z['depth'] if 'depth' in z.files else z['depth_mm']
    depth = depth_to_mm(depth_raw)
    K = np.asarray(z['intrinsic'], dtype=np.float64)

    T_bf = np.eye(4)
    if 'flange_pose' in z.files and z['flange_pose'] is not None and z['flange_pose'].size == 7:
        v = np.asarray(z['flange_pose'], dtype=np.float64)
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = v[:3]
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = v[3:7]
        T_bf = pose_to_matrix(pose)

    yolo = YOLO(str(WS / 'models' / 'best.pt'))
    res = yolo.predict(color_bgr, conf=0.35, verbose=False)[0]
    n = 0 if res.boxes is None else len(res.boxes)
    print(f'[OK] 离线 YOLO ({data_path.name}): {n} 个实例')
    assert n > 0, '离线样例没有识别到目标'

    det = GraspNetDetector(str(WS / 'weights' / 'checkpoint-rs.tar'))
    T_fc = load_hand_eye(str(WS / 'calib' / 'hand_eye.yaml'))
    found = 0
    for i in range(n):
        H, W = color_bgr.shape[:2]
        mask = np.zeros((H, W), np.uint8)
        if getattr(res, 'masks', None) is not None:
            cv2.fillPoly(mask, [res.masks.xy[i].astype(np.int32)], 1)
        else:
            x1, y1, x2, y2 = res.boxes.xyxy[i].cpu().numpy().astype(int)
            mask[y1:y2, x1:x2] = 1
        mask = cv2.dilate(mask, np.ones((21, 21), np.uint8))
        end_points, cloud_obj = det.preprocess(color_bgr, depth, K, mask)
        gg = det.postprocess(det.detect(end_points), cloud_obj, top_k=20)
        if len(gg) == 0:
            continue
        g = gg[0]
        T_cg = np.eye(4)
        T_cg[:3, :3], T_cg[:3, 3] = g.rotation_matrix, g.translation
        T_bg = T_bf @ T_fc @ T_cg
        T_bt = tcp_from_grasp(T_bg)
        pose = matrix_to_pose(T_bt)
        assert np.isfinite([pose.position.x, pose.position.y, pose.position.z] +
                           [pose.orientation.x, pose.orientation.y,
                            pose.orientation.z, pose.orientation.w]).all()
        found += 1
        cls_name = res.names[int(res.boxes.cls[i])]
        print(f'  {cls_name}: score={g.score:.2f} width={g.width:.3f}m '
              f'tcp_base={np.round(T_bt[:3, 3], 3).tolist()}')
    assert found > 0, '离线 GraspNet 没有产生抓取'
    print(f'[OK] 离线 YOLO+GraspNet+手眼变换: {found} 个实例有抓取')

def check_bridge_smoothing():
    """验证 moveit_bridge 的零相位平滑：端点保持、偏差受控、抖动被压下去。"""
    from grasp2_demo.moveit_bridge import _savgol_smooth

    n = 101
    t = np.linspace(0.0, 1.0, n)
    clean = np.zeros((n, 2))
    clean[:, 0] = np.sin(np.pi * t) * 0.4
    clean[:, 1] = clean[:, 0] ** 2
    noisy = clean.copy()
    rng = np.random.default_rng(1)
    noisy[1:-1] += rng.normal(0.0, 0.004, size=(n - 2, 2))   # ~0.23° 关节抖动
    q_s, dev = _savgol_smooth(noisy, 11, 3, np.radians(1.0))
    assert np.allclose(q_s[0], noisy[0]) and np.allclose(q_s[-1], noisy[-1])
    assert dev <= np.radians(1.0) + 1e-9
    # 相邻拍差分（速度方向突变）指标应明显下降
    rough_before = float(np.mean(np.abs(np.diff(noisy, n=2, axis=0))))
    rough_after = float(np.mean(np.abs(np.diff(q_s, n=2, axis=0))))
    assert rough_after < rough_before * 0.6, (rough_before, rough_after)
    print(f'[OK] moveit_bridge 平滑：偏差 {math.degrees(dev):.2f}°，'
          f'二阶差分 {rough_before:.4f}→{rough_after:.4f}')


def main():
    """解析参数并顺序执行全部离线自检。"""
    ap = argparse.ArgumentParser()
    ap.add_argument('--vision', action='store_true', help='额外运行离线 YOLO+GraspNet')
    args = ap.parse_args()
    check_assets()
    check_ik()
    check_bridge_smoothing()
    check_planning()
    if args.vision:
        check_vision()
    print('\n=== 离线自检通过（未向机械臂发送任何命令）===')


if __name__ == '__main__':
    main()
