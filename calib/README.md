# 手眼标定文件说明

`hand_eye.yaml` 是眼在手上（eye-in-hand）标定结果，核心字段：

```yaml
T_flange_cam:
  - [r00, r01, r02, tx]
  - [r10, r11, r12, ty]
  - [r20, r21, r22, tz]
  - [0,   0,   0,   1]
```

含义：相机彩色光学系相对 Piper 法兰系的齐次变换 `T_flange_cam`。
相机光学系遵循 `X 右 / Y 下 / Z 前`。

视觉节点还兼容旧 `piper_hand_eye` 格式（`T_base_camera.matrix` 且 `mode: eye_in_hand`），
但其语义同样是 `T_flange_cam`。

## 校验

```bash
source ~/grasp2_ws/setup.bash
python3 ~/grasp2_ws/scripts/selftest.py
```

脚本会检查：

- 文件存在；
- 是 4x4 有限矩阵；
- 旋转部分行列式为正（右手旋转）。

## 标定失效的迹象

- 网格/桌面在基座系下随机械臂姿态转动而倾斜；
- 目标位置整体在某个方向偏移固定厘米数；
- 夹爪手指投影到图像与真实指尖错位；
- 同一桌面两个不同臂姿态重建出的平面不一致。

重新固定相机、拆装夹爪/法兰或改镜头后必须重新标定。
