# -*- coding: utf-8 -*-
"""GraspNet-1Billion 最小推理封装（相机/Ros 无关）。

输入：对齐好的彩色图 + 毫米深度图 + 彩色内参 + 可选实例掩码
输出：graspnetAPI.GraspGroup（按分数降序），每个元素包含：
      score / width / depth / rotation_matrix / translation

GraspNet 每个候选抓取在相机光学系下定义：
    X = 接近方向，Y = 开合方向，Z = X × Y

依赖已在 third_party 中随工作空间携带：
  * graspnet-baseline（已适配 PyTorch 2.x，见 scripts/patch_graspnet_for_torch2.py）
  * graspnetAPI
  * grasp_nms（纯 numpy NMS 替代已失效的官方 CUDA 包）

两个 CUDA 算子 pointnet2 与 knn_pytorch 由 scripts/build_graspnet_ops.sh
按新机器 GPU 架构编译到用户 site-packages。这里必须先 import torch，
再 import pointnet2，保证 libc10.so 已被加载。
"""
import os
import sys

import numpy as np

from .paths import find_workspace

_WS = find_workspace()
_BASE = os.path.join(str(_WS), 'third_party', 'graspnet-baseline')
for _p in (
    _BASE,
    os.path.join(_BASE, 'models'),
    os.path.join(_BASE, 'utils'),
    os.path.join(_BASE, 'pointnet2'),
    os.path.join(_BASE, 'dataset'),
    str(_WS / 'third_party' / 'graspnetAPI'),
):
    if _p not in sys.path:
        sys.path.append(_p)
if str(_WS / 'third_party' / 'grasp_nms') not in sys.path:
    # graspnetAPI 内部 import grasp_nms；本地垫片路径加入 sys.path 即可。
    sys.path.append(str(_WS / 'third_party'))

import cv2  # noqa: E402
import torch  # noqa: E402

from graspnet import GraspNet, pred_decode  # noqa: E402
from graspnetAPI import GraspGroup  # noqa: E402
from collision_detector import ModelFreeCollisionDetector  # noqa: E402
from data_utils import CameraInfo, create_point_cloud_from_depth_image  # noqa: E402


class GraspNetDetector:
    """加载一次模型，可对多帧/多个 YOLO 实例反复推理。"""

    def __init__(self, checkpoint_path: str, num_view: int = 300,
                 num_point: int = 20000, collision_thresh: float = 0.01,
                 voxel_size: float = 0.01, device: str | None = None):
        """初始化推理器：选择设备、构建网络并加载 checkpoint 权重。"""
        self.num_point = int(num_point)
        self.collision_thresh = float(collision_thresh)
        self.voxel_size = float(voxel_size)
        if device is None or str(device).lower() == 'auto':
            self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(str(device))

        # 网络超参数必须与训练权重一致；num_view/num_point 可在性能不足时调小。
        self.net = GraspNet(
            input_feature_dim=0,
            num_view=int(num_view),
            num_angle=12,
            num_depth=4,
            cylinder_radius=0.05,
            hmin=-0.02,
            hmax_list=[0.01, 0.02, 0.03, 0.04],
            is_training=False,
        )
        self.net.to(self.device)

        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f'GraspNet 权重不存在: {checkpoint_path}')
        # checkpoint-rs.tar 是可信的本地训练产物，包含非张量 Python 对象；
        # PyTorch 2.6+ 需显式 weights_only=False。
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        self.net.load_state_dict(ckpt['model_state_dict'])
        self.net.eval()
        print(f'[GraspNet] 权重={checkpoint_path} epoch={ckpt.get("epoch", "?")} '
              f'device={self.device}')

    def preprocess(self, color_bgr: np.ndarray, depth_mm: np.ndarray,
                   K: np.ndarray, workspace_mask=None,
                   min_depth_m: float = 0.05, max_depth_m: float = 2.0):
        """RGB-D -> GraspNet end_points + 有效点云（相机系，米）。

        color_bgr 与 depth_mm 必须已经同分辨率对齐；K 使用彩色/对齐深度内参。
        """
        H, W = depth_mm.shape[:2]
        if color_bgr.shape[:2] != (H, W):
            raise RuntimeError(
                f'彩色图 {color_bgr.shape[:2]} 与深度图 {(H, W)} 未对齐')
        if workspace_mask is not None and workspace_mask.shape[:2] != (H, W):
            workspace_mask = cv2.resize(
                workspace_mask.astype(np.uint8), (W, H),
                interpolation=cv2.INTER_NEAREST).astype(bool)

        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        camera = CameraInfo(float(W), float(H),
                            float(K[0, 0]), float(K[1, 1]),
                            float(K[0, 2]), float(K[1, 2]), 1000.0)
        cloud = create_point_cloud_from_depth_image(depth_mm, camera, organized=True)

        depth_m = depth_mm.astype(np.float32) / 1000.0
        valid = (depth_m > float(min_depth_m)) & (depth_m < float(max_depth_m))
        if workspace_mask is not None:
            valid &= workspace_mask.astype(bool)
        cloud_masked = cloud[valid]
        color_masked = color_rgb[valid]
        if len(cloud_masked) == 0:
            raise RuntimeError('掩码内没有有效深度点（透明/反光物体常见）')

        # 固定随机种子：同一帧 RGB-D 每次采样相同，结果可复现、便于现场排障。
        rng = np.random.default_rng(12345)
        if len(cloud_masked) >= self.num_point:
            idx = rng.choice(len(cloud_masked), self.num_point, replace=False)
        else:
            idx = np.concatenate([
                np.arange(len(cloud_masked)),
                rng.choice(len(cloud_masked),
                           self.num_point - len(cloud_masked), replace=True),
            ])

        end_points = {
            'point_clouds': torch.from_numpy(
                cloud_masked[idx][None].astype(np.float32)).to(self.device),
            'cloud_colors': color_masked[idx].astype(np.float32),
        }
        return end_points, cloud_masked.astype(np.float32)

    @torch.no_grad()
    def detect(self, end_points):
        """网络前向 + 解码，返回未过滤的 GraspGroup。"""
        end_points = self.net(end_points)
        grasp_preds = pred_decode(end_points)
        return GraspGroup(grasp_preds[0].detach().cpu().numpy())

    def postprocess(self, gg: GraspGroup, cloud_scene: np.ndarray,
                    top_k: int = 80, approach_dist: float = 0.05) -> GraspGroup:
        """碰撞过滤 → NMS → 分数降序 → 截断。

        重要：碰撞检测应使用**全场景点云**，不仅是目标掩码点云。
        否则 GraspNet 不知道桌面存在，容易输出从水平方向穿桌的候选。
        """
        if len(gg) == 0:
            return gg
        if self.collision_thresh > 0 and len(cloud_scene) > 0:
            detector = ModelFreeCollisionDetector(
                cloud_scene.astype(np.float32), voxel_size=self.voxel_size)
            collision = detector.detect(
                gg, approach_dist=float(approach_dist),
                collision_thresh=float(self.collision_thresh))
            gg = gg[~collision]
        if len(gg) == 0:
            return gg
        gg.nms()
        gg.sort_by_score()
        return gg[:int(top_k)]

# 可视化/深度对齐函数已移到 cloud_utils.py；这里继续导出以兼容旧调用。
from .cloud_utils import align_depth_to_color, draw_gripper_rects, gripper_local_rects  # noqa: E402,F401
