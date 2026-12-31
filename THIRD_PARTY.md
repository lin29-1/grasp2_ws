# 第三方组件与许可证说明

本仓库的自研代码（`src/grasp2_demo/`、`scripts/`、根目录脚本及文档）采用
根目录 [`LICENSE`](LICENSE) 中的 Apache-2.0 许可证。

为了能在一台新机器上离线复现，仓库内随源码携带了以下第三方组件。它们保留各自
上游许可证；根目录 Apache-2.0 **不覆盖**这些目录内的代码与二进制资产。

| 目录 | 组件 | 上游 | 许可证 | 备注 |
|---|---|---|---|---|
| `src/OrbbecSDK_ROS2/` | Orbbec ROS 2 相机驱动 + OrbbecSDK | <https://github.com/orbbec/OrbbecSDK_ROS2> | Apache-2.0 | 含 `orbbec_camera/LICENSE`、`NOTICE` 及预编译 `SDK/lib/` |
| `src/agx_arm_ros/` | AgileX Piper ROS 2 驱动与 MoveIt 配置 | <https://github.com/agilexrobotics/agx_arm_ros> | Apache-2.0 | 精简保留 `agx_arm_ctrl/msgs/description/moveit` |
| `third_party/pyAgxArm/` | AgileX Piper Python SDK | <https://github.com/agilexrobotics/pyAgxArm> | LGPL-3.0-only | 通过 `PYTHONPATH` 直接引用，未修改上游代码 |
| `third_party/graspnet-baseline/` | GraspNet 推理网络与 CUDA 算子 | <https://github.com/graspnet/graspnet-baseline> | 学术/非商业研究许可（见目录内 `LICENSE`） | 已应用 PyTorch 2.x 兼容补丁，补丁脚本见 `scripts/patch_graspnet_for_torch2.py` |
| `third_party/graspnetAPI/` | GraspNet 抓取表示与可视化库 | <https://github.com/graspnet/graspnetAPI> | MIT | 原样携带 |
| `third_party/grasp_nms/` | GraspNet NMS 纯 numpy 兼容垫片 | 本项目自研 | Apache-2.0 | 替代已失效的官方 CUDA NMS 包，接口保持兼容 |

## 模型与权重

- `models/best.pt`：本项目使用 Ultralytics YOLOv8-seg 训练的本地分割权重
  （当前类别 `test_tube`、`red_block`）。Ultralytics 框架的许可证请参考其上游仓库。
- `weights/checkpoint-rs.tar`：GraspNet-1Billion 预训练权重，遵循 GraspNet 的学术/
  非商业使用条款；商用前请自行确认授权。

## 修改说明

- `src/OrbbecSDK_ROS2/`、`src/agx_arm_ros/`、`third_party/pyAgxArm/`、
  `third_party/graspnetAPI/` 保持上游实现不变（仅裁掉与本项目无关的包/平台）；
- `third_party/graspnet-baseline/` 仅通过 `scripts/patch_graspnet_for_torch2.py`
  做 PyTorch 2.x 兼容替换；
- 本项目的功能代码集中在 `src/grasp2_demo/`，脚本在 `scripts/`。

> 如需公开分发或商用，请逐一核对上表各组件的许可证条款，尤其是 GraspNet 的
> 学术/非商业限制和 pyAgxArm 的 LGPL-3.0 要求。
