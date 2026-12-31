#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只读深度探针：量某类别（默认 test_tube）掩码内的深度覆盖率。

用途：透明/黑色目标（如黑色试管盖）是结构光相机的弱项，本脚本用来回答
“这个目标到底有没有深度、深度是从目标上来的还是从周围桌面上来的”。

安全：只订阅话题，不发布任何 /grasp2/control/* 或 /grasp2/tcp_pose，
      不会让机械臂产生任何运动。

用法（先 source setup.bash，且 demo.launch.py 的相机驱动在跑）：
  python3 scripts/depth_probe.py                     # 测 test_tube，取 5 帧
  python3 scripts/depth_probe.py --class red_block
  python3 scripts/depth_probe.py --dilate 0          # 不外扩，只看掩码本身
  python3 scripts/depth_probe.py --save              # 同时存 npz 到 test_data/

判读：
  core = YOLO 掩码内部（目标本体）
  ring = mask_dilate_px 外扩出来的环带（基本是桌面/背景）
  若 core 有效率很低而 ring 很高，说明当前点云主要来自桌面，
  抓取高度/宽度会被背景带偏 —— 需要减小外扩或换策略。
"""
import argparse
import math
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                                'src', 'grasp2_demo'))
from grasp2_demo.cloud_utils import cloud_from_depth          # noqa: E402
from grasp2_demo.image_utils import depth_to_mm, image_to_numpy  # noqa: E402


def band_masks(mk, d_px):
    """返回 (core, ring) 布尔掩码；d_px<=0 时 ring 为空。"""
    core = mk > 0
    if d_px <= 0:
        return core, np.zeros_like(core)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d_px + 1, 2 * d_px + 1))
    dil = cv2.dilate(mk.astype(np.uint8), k) > 0
    return core, dil & ~core


def ref_annulus(mk, r_in, r_out):
    """目标外围一圈“参考环带”，用来估计该处桌面的真实深度。

    只有拿到局部桌面基准，才能判断 core 的深度到底是物体顶面，
    还是透过失效针孔看到的桌面本身。
    """
    ki = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_in + 1, 2 * r_in + 1))
    ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_out + 1, 2 * r_out + 1))
    inner = cv2.dilate(mk.astype(np.uint8), ki) > 0
    outer = cv2.dilate(mk.astype(np.uint8), ko) > 0
    return outer & ~inner


def _fit_plane_robust(P, iters=4, keep=0.6):
    """带离群点剔除的平面拟合：n·p = d。

    参考环里常混进机械臂、标定板、深度黑洞边缘等非桌面像素，普通最小二乘
    会被它们拉偏（实测残差 std 可达 0.54），所以这里迭代裁剪最差的一部分点。
    """
    n = np.array([0.0, 0.0, 1.0])
    d = 1.0
    for _ in range(iters):
        A = P
        n, _, _, _ = np.linalg.lstsq(A, np.ones(len(A), dtype=np.float64), rcond=None)
        nn = float(np.linalg.norm(n))
        if nn < 1e-12:
            return None, None
        n = n / nn
        d = 1.0 / nn
        res = np.abs(P @ n - d)
        thr = float(np.quantile(res, keep))
        P = P[res <= thr]
        if len(P) < 60:
            return None, None
    return n, d


def table_plane_and_delta(D, K, core, ref):
    """用参考环鲁棒拟合局部桌面平面，再算 core 有效点相对桌面的高度差。

    返回 (deltas, ratio)：
      deltas  每个 core 有效点的 (桌面预测深度 - 实测深度)，>0 表示比桌面近（凸起）
      ratio   有效点到掩码质心的归一化半径均值（≈0.67 表示均匀铺满内部，
              >0.85 表示集中在轮廓边缘）
    """
    ys, xs = np.nonzero(ref)
    z = D[ref].astype(np.float64)
    ok = z > 0
    if ok.sum() < 120:
        return None, None
    xs, ys, z = xs[ok].astype(np.float64), ys[ok].astype(np.float64), z[ok]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    P = np.stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z], axis=1)
    n, d = _fit_plane_robust(P)
    if n is None:
        return None, None
    ys2, xs2 = np.nonzero(core)
    zc = D[core].astype(np.float64)
    okc = zc > 0
    if okc.sum() < 5:
        return None, None
    xs2, ys2, zc = xs2[okc].astype(np.float64), ys2[okc].astype(np.float64), zc[okc]
    dirx = (xs2 - cx) / fx
    diry = (ys2 - cy) / fy
    denom = n[0] * dirx + n[1] * diry + n[2]
    with np.errstate(divide='ignore', invalid='ignore'):
        zt = d / denom
        delta = zt - zc
    good = np.isfinite(delta) & (np.abs(delta) < 400.0)
    if good.sum() < 5:
        return None, None
    area = float(core.sum())
    r_eq = math.sqrt(area / math.pi) if area > 0 else 1.0
    # 必须用整个掩码的质心；用有效点自身质心会“自居中”，把边缘分布也压成 0.5
    ay, ax = np.nonzero(core)
    cxx, cyy = float(ax.mean()), float(ay.mean())
    rad = np.sqrt((xs2 - cxx) ** 2 + (ys2 - cyy) ** 2) / max(r_eq, 1.0)
    return delta[good], float(np.mean(rad[good]))


def report(tag, D, m):
    """打印单个掩码区域的深度覆盖率与中位深度，返回 (有效像素数, 中位深度 mm)。"""
    n = int(m.sum())
    if n == 0:
        print('    %-14s %5d px   (空)' % (tag, 0))
        return 0, float('nan')
    dz = D[m]
    v = dz > 0
    med = float(np.median(dz[v])) if v.any() else float('nan')
    print('    %-14s %5d px   有效深度 %5.1f%%   中位深度 %6.0f mm'
          % (tag, n, 100.0 * v.mean(), med))
    return int(v.sum()), med


def main():
    """解析命令行参数，订阅相机 RGB-D 帧并运行 YOLO 深度诊断。"""
    ap = argparse.ArgumentParser()
    ap.add_argument('--class', dest='cls', default='test_tube')
    ap.add_argument('--conf', type=float, default=0.30)
    ap.add_argument('--dilate', type=int, default=20,
                    help='与 config 的 mask_dilate_px 保持一致（默认 20）')
    ap.add_argument('--frames', type=int, default=5)
    ap.add_argument('--model', default='')
    ap.add_argument('--save', action='store_true')
    ap.add_argument('--watch', action='store_true',
                    help='持续打印盖芯/桌面读数，用来做“抬高试管看读数动不动”的零标定判决实验')
    ap.add_argument('--cap-diameter', type=float, default=0.0, metavar='MM',
                    help='盖子真实直径(mm)。给了就用表观尺寸独立反算距离，'
                         '完全不依赖深度传感器——随机管高场景下最稳的定高方式')
    ap.add_argument('--ref', type=int, nargs=2, default=(25, 45),
                    metavar=('R_IN', 'R_OUT'),
                    help='局部桌面参考环带的内外半径(px)，默认 25 45')
    a = ap.parse_args()

    ws = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    model = a.model or os.path.join(ws, 'models', 'best.pt')
    if not os.path.exists(model):
        print('找不到模型:', model)
        return 2

    from ultralytics import YOLO
    yolo = YOLO(model)
    names = yolo.names if isinstance(yolo.names, dict) else dict(enumerate(yolo.names))

    rclpy.init()
    node = Node('depth_probe')
    qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
    sync = ApproximateTimeSynchronizer(
        [Subscriber(node, Image, '/grasp2_camera/color/image_raw', qos_profile=qos),
         Subscriber(node, Image, '/grasp2_camera/depth/image_raw', qos_profile=qos)],
        queue_size=10, slop=0.20)
    box = {'K': None}
    node.create_subscription(CameraInfo, '/grasp2_camera/color/camera_info',
                             lambda m: box.__setitem__('K', np.asarray(m.k).reshape(3, 3)), 10)
    got = []
    sync.registerCallback(lambda i, d: got.append((i, d)))

    print('等待 RGB-D 帧（相机驱动需在运行）...', flush=True)
    t0 = time.time()
    while not got and time.time() - t0 < 15:
        rclpy.spin_once(node, timeout_sec=0.1)
    if not got:
        print('  15s 内没收到成对 RGB-D。请确认相机驱动在跑且 depth_registration=true。')
        return 1

    if a.watch:
        # 判决实验：不需要知道盖子直径或管高。
        #   先记录试管在桌面上的读数，再把试管整体抬高 ~30mm（垫本书/用手举着）：
        #   · core 中位深度跟着变小 ~30mm  → 深度测的就是盖子本身（可用）
        #   · core 中位深度几乎不动        → 那 5%% 是针孔/轮廓漏出的桌面（不可用）
        # 内参没到就什么都算不出来，这里必须等到，否则会静默不出行
        tw = time.time()
        while box['K'] is None and time.time() - tw < 10:
            rclpy.spin_once(node, timeout_sec=0.1)
        if box['K'] is None:
            print('  拿不到 /grasp2_camera/color/camera_info，无法反投影。')
            return 1
        print('\n实时观测中（Ctrl-C 退出）。请把试管抬高约 30mm 再放下，观察 core 是否跟随。\n')
        print('%8s %8s %8s %8s %8s' % ('t(s)', 'core_mm', 'cover%', 'ref_mm', 'gap_mm'))
        t_start = time.time()
        last = 0.0
        while time.time() - t_start < 180:
            while not got:
                rclpy.spin_once(node, timeout_sec=0.1)
                if time.time() - t0 > 200:
                    break
            if not got:
                break
            img_msg, dep_msg = got.pop(0)
            if box['K'] is None:
                continue
            now = time.time()
            if now - last < 0.5:
                continue
            last = now
            last = now
            C = image_to_numpy(img_msg)
            if img_msg.encoding == 'rgb8':
                C = cv2.cvtColor(C, cv2.COLOR_RGB2BGR)
            D = depth_to_mm(image_to_numpy(dep_msg))
            res = yolo.predict(C, conf=a.conf, verbose=False)[0]
            if res.boxes is None or res.masks is None or len(res.boxes) == 0:
                print('%8.1f %8s  (画面里没有 %s，或 conf 太高)'
                      % (now - t_start, '- 无检出', a.cls))
                continue
            found = False
            for i in range(len(res.boxes)):
                cid = int(res.boxes.cls[i])
                if names.get(cid, str(cid)) != a.cls:
                    continue
                found = True
                mk = (res.masks.data[i].cpu().numpy() > 0.5).astype(np.uint8)
                mk = cv2.resize(mk, (C.shape[1], C.shape[0]),
                                interpolation=cv2.INTER_NEAREST)
                core, _ = band_masks(mk, 0)
                dz = D[core]
                v = dz > 0
                if v.sum() == 0:
                    print('%8.1f %8s %7.1f%%' % (now - t_start, '全无效', 0.0))
                    continue
                cm = float(np.median(dz[v]))
                ref = ref_annulus(mk, int(a.ref[0]), int(a.ref[1]))
                rz = D[ref]
                rv = rz > 0
                rm = float(np.median(rz[rv])) if rv.sum() >= 20 else float('nan')
                print('%8.1f %8.0f %7.1f%% %8.0f %+8.0f'
                      % (now - t_start, cm, 100.0 * v.mean(), rm,
                         (rm - cm) if np.isfinite(rm) else float('nan')))
            if not found:
                seen = sorted({names.get(int(c), str(int(c)))
                               for c in res.boxes.cls.tolist()})
                print('%8.1f %8s  当前检出=%s' % (now - t_start, '- 无该类', seen))
            if now - t_start > 180:
                break
        return 0

    hit = 0
    tried = 0
    while hit < a.frames and tried < a.frames * 12:
        while not got:
            rclpy.spin_once(node, timeout_sec=0.1)
            if time.time() - t0 > 60:
                break
        if not got:
            break
        img_msg, dep_msg = got.pop(0)
        tried += 1
        if box['K'] is None:
            continue
        C = image_to_numpy(img_msg)
        if img_msg.encoding == 'rgb8':
            C = cv2.cvtColor(C, cv2.COLOR_RGB2BGR)
        D = depth_to_mm(image_to_numpy(dep_msg))
        K = box['K']

        res = yolo.predict(C, conf=a.conf, verbose=False)[0]
        if res.boxes is None or res.masks is None or len(res.boxes) == 0:
            continue
        for i in range(len(res.boxes)):
            cid = int(res.boxes.cls[i])
            if names.get(cid, str(cid)) != a.cls:
                continue
            mk = (res.masks.data[i].cpu().numpy() > 0.5).astype(np.uint8)
            mk = cv2.resize(mk, (C.shape[1], C.shape[0]), interpolation=cv2.INTER_NEAREST)
            core, ring = band_masks(mk, a.dilate)
            hit += 1
            ys, xs = np.nonzero(core)
            print('\n[帧%d] %s conf=%.2f  包围盒 %dx%d px  面积=%d'
                  % (hit, a.cls, float(res.boxes.conf[i]),
                     xs.max() - xs.min() + 1, ys.max() - ys.min() + 1, core.sum()))
            mc = report('core(目标)', D, core)[1]
            if a.dilate > 0:
                report('ring(外扩)', D, ring)
                report('合并(实际用)', D, core | ring)
            # ---- 独立测距：已知盖子直径 → 表观尺寸反算距离 ----
            if a.cap_diameter > 0:
                fx_ = float(box['K'][0, 0]) if box['K'] is not None else float('nan')
                # 用等效圆直径而非 bbox：bbox 会被粘连/锯齿放大
                d_px = 2.0 * math.sqrt(max(core.sum(), 1) / math.pi)
                z_size = a.cap_diameter * fx_ / d_px if fx_ > 0 else float('nan')
                print('    表观等效直径 %.1f px  →  按直径 %.1fmm 反算 z = %.0f mm'
                      '   (不依赖深度)' % (d_px, a.cap_diameter, z_size))
                if np.isfinite(mc) and np.isfinite(z_size):
                    print('    与深度读数差 = %+.0f mm  (<10mm 说明深度读的是盖子本身)'
                          % (z_size - mc))
            # ---- 关键判读 A：平面拟合 + 逐像素高度差 ----
            if box['K'] is not None:
                deltas, rr = table_plane_and_delta(D, box['K'], core,
                                                   ref_annulus(mk, int(a.ref[0]),
                                                               int(a.ref[1])))
                if deltas is not None:
                    up = float(np.median(deltas))
                    frac = 100.0 * float((deltas > 6.0).mean())
                    print('    逐像素高度差(桌面-目标): 中位 %+.1f mm  >6mm 占比 %.0f%%'
                          % (up, frac))
                    print('    有效点归一化半径均值 %.2f  (%.2f≈铺满内部→真实表面; '
                          '>0.85≈只贴在边缘→针孔漏出)' % (rr, rr))
                    if up > 6.0 and frac > 50.0 and rr < 0.85:
                        print('    >>> 判定 A：盖子顶面被真实测到（稀疏但可用）')
                    elif abs(up) <= 6.0 or frac < 20.0:
                        print('    >>> 判定 B：core 深度≈桌面，盖子本身没有深度')
                    else:
                        print('    >>> 判定 不确定：介于两者之间，建议加 --save 复盘')
            # ---- 关键判读：core 的深度是物体顶面，还是透过针孔看到的桌面？ ----
            ref = ref_annulus(mk, int(a.ref[0]), int(a.ref[1]))
            rz = D[ref]
            rv = rz > 0
            if rv.sum() >= 20:
                table = float(np.median(rz[rv]))
                obj = mc if np.isfinite(mc) else float('nan')
                dh = table - obj
                print('    %-14s %5d px   有效深度 %5.1f%%   中位深度 %6.0f mm'
                      % ('桌面参考环', int(ref.sum()), 100.0 * rv.mean(), table))
                if np.isfinite(dh):
                    verdict = ('目标确实高出桌面 → core 是物体表面'
                               if dh > 6.0 else
                               'core ≈ 桌面 → 那 5%% 只是针孔看到的桌面，目标本身无深度'
                               if abs(dh) <= 6.0 else
                               'core 比桌面更远 → 掩码可能贴到了背景/误检')
                    print('    >>> 高度差(桌面 - 目标) = %+.0f mm   判定: %s'
                          % (dh, verdict))
            else:
                print('    桌面参考环有效点不足(%d)，无法判定高度差' % int(rv.sum()))
            # 真正进入点云的三维点：看高度分布是否被背景支配
            pts = cloud_from_depth(D, K, mask=(core | ring if a.dilate > 0 else core))
            if len(pts) >= 5:
                # cloud_from_depth 返回的是相机系「米」，这里统一换算成 mm 显示
                zmm = pts[:, 2] * 1000.0
                print('    点云 %d 点  z: 5/50/95%% = %.0f/%.0f/%.0f mm'
                      % (len(pts), *np.percentile(zmm, [5, 50, 95])))
                if a.dilate > 0:
                    pc = cloud_from_depth(D, K, mask=core)
                    print('    仅 core 点云 %d 点%s'
                          % (len(pc), '  ← 不足 30 点会被 vision_node 跳过'
                             if len(pc) < 30 else ''))
            if a.save:
                out = os.path.join(ws, 'test_data', 'probe_%02d.npz' % hit)
                np.savez(out, color_bgr=C, depth=D.astype(np.uint16), intrinsic=K)
                print('    已存', out)
            if hit >= a.frames:
                break

    print('\n完成：分析 %d 帧，命中 %d 个 %s 实例。' % (tried, hit, a.cls))
    if hit == 0:
        print('提示：画面里没有 %s，或 conf 太高。可加 --conf 0.15 或 --class 换类别。' % a.cls)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('\n已中断')
        raise SystemExit(0)
    except Exception as exc:                    # noqa: BLE001
        # 被 timeout/kill 打断时 rclpy 会抛 ExternalShutdownException，
        # 不该给用户吐一整段 traceback
        name = type(exc).__name__
        if 'Shutdown' in name or 'not initialized' in str(exc):
            raise SystemExit(0)
        raise
