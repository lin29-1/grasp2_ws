#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
GraspNet-baseline 移植补丁脚本（PyTorch 1.x  →  PyTorch 2.14 / CUDA 13 / Py3.12）
=============================================================================

【为什么需要这个脚本】
    graspnet-baseline 官方仓库写于 PyTorch 1.6 时代，其 C++/CUDA 扩展用了
    一批在 PyTorch 2.x 中已被删除或废弃的 API，直接编译会报错。本脚本把
    这些旧 API 逐一替换为现代等价写法，并在每个被修改的文件头部插入中文
    说明，方便日后对照 upstream 升级。

【修改清单】
    1. pointnet2/_ext_src/include/utils.h
       - CHECK_CUDA 宏里 x.type().is_cuda()  →  x.is_cuda()
         （Tensor.type() 返回的 DeprecatedTypeProperties 在 2.x 已移除）
    2. pointnet2/_ext_src/src/*.cpp（5 个文件）
       - .type().is_cuda()  →  .is_cuda()
       - .data<T>()         →  .data_ptr<T>()
         （data<T>() 自 1.7 起废弃，2.x 中彻底删除）
    3. pointnet2/_ext_src/include/cuda_utils.h
       - 全局 max/min  →  std::max/std::min，并补 #include <algorithm>
         （CUDA 13 的头文件不再向宿主代码隐式提供全局 max/min）
    4. knn/src/knn.h
       - .data<T>()         →  .data_ptr<T>()
       - .type().is_cuda()  →  .is_cuda()
       - AT_ERROR(...)      →  TORCH_CHECK(false, ...)
    5. dataset/graspnet_dataset.py
       - from torch._six import container_abcs  →  import collections.abc
         （torch._six 兼容层在 PyTorch 1.9 就被删除了）
    6. demo.py
       - torch.load(...) 补充 map_location='cpu', weights_only=False
         （PyTorch 2.6 起 weights_only 默认 True，会拒绝加载含非张量对象
          的旧 checkpoint；此处加载的是本地可信权重文件）
    7. utils/loss_utils.py
       - torch.cross(a, b)  →  torch.cross(a, b, dim=-1)
         （消除 PyTorch 2.x 的弃用警告，语义不变）

【用法】
    python3 scripts/patch_graspnet_for_torch2.py
    脚本是幂等的：已经打过补丁的文件会自动跳过。
=============================================================================
"""

import os
import sys

# 工作空间根目录（本脚本位于 <ws>/scripts/ 下）
WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(WS, 'third_party', 'graspnet-baseline')

# C/C++/CUDA 文件头部插入的注释模板（// 风格）
CPP_HEADER = """// =============================================================================
// [移植补丁] 本文件已被 scripts/patch_graspnet_for_torch2.py 修改，
// 以适配 PyTorch 2.x / CUDA 13：
//   - Tensor.type().is_cuda() -> Tensor.is_cuda()
//   - Tensor.data<T>()        -> Tensor.data_ptr<T>()
//   - 全局 max/min            -> std::max/std::min（见 cuda_utils.h）
//   - AT_ERROR                -> TORCH_CHECK(false, ...)（见 knn.h）
// 原始代码来自 https://github.com/graspnet/graspnet-baseline
// =============================================================================
"""

# Python 文件头部插入的注释模板（# 风格）
PY_HEADER = """# =============================================================================
# [移植补丁] 本文件已被 scripts/patch_graspnet_for_torch2.py 修改，
# 以适配 PyTorch 2.x / Python 3.12（详见脚本头部说明）。
# =============================================================================
"""


def patch_file(relpath, replacements, header, marker):
    """对单个文件执行一组精确字符串替换，并插入说明性文件头。

    参数:
        relpath:      相对 graspnet-baseline 根目录的文件路径
        replacements: [(旧字符串, 新字符串, 期望出现次数), ...]
                      期望次数用于自检：若 upstream 代码变动导致匹配数
                      不符，立即报错而不是悄悄改错。
        header:       插入到文件头部的注释块
        marker:       幂等标记；文件已含该标记则跳过
    """
    path = os.path.join(BASE, relpath)
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()

    if marker in text:
        print(f'[跳过] {relpath}（已打过补丁）')
        return

    for old, new, count in replacements:
        found = text.count(old)
        if found != count:
            raise RuntimeError(
                f'{relpath}: 期望找到 {count} 处 "{old}"，实际 {found} 处。'
                f'upstream 代码可能已变化，请人工检查！')
        text = text.replace(old, new)

    # 把说明头插到原有版权注释之后、正文之前
    text = header + text
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
    print(f'[完成] {relpath}（{len(replacements)} 组替换）')


def main():
    """对 third_party/graspnet-baseline 应用 PyTorch 2.x 兼容补丁（可重复执行）。"""
    if not os.path.isdir(BASE):
        sys.exit(f'错误：找不到 {BASE}，请先克隆 graspnet-baseline。')

    # ---- 1. CHECK_CUDA 宏：去掉已删除的 .type() 中转层 -------------------
    patch_file(
        'pointnet2/_ext_src/include/utils.h',
        [('x.type().is_cuda()', 'x.is_cuda()', 1)],
        CPP_HEADER, '[移植补丁]')

    # ---- 2. 五个算子桥接 .cpp：is_cuda() 与 data_ptr<T>() ----------------
    # 每个文件的替换次数按实际源码统计，作为自检基准。
    cpp_files = {
        # 文件名: (.type().is_cuda() 次数, data<float> 次数, data<int> 次数)
        'ball_query.cpp':     (2, 2, 1),
        'cylinder_query.cpp': (2, 3, 1),
        'group_points.cpp':   (4, 4, 2),
        'interpolate.cpp':    (6, 9, 3),
        'sampling.cpp':       (5, 6, 3),
    }
    for name, (n_type, n_float, n_int) in cpp_files.items():
        patch_file(
            f'pointnet2/_ext_src/src/{name}',
            [('.type().is_cuda()', '.is_cuda()', n_type),
             ('.data<float>()', '.data_ptr<float>()', n_float),
             ('.data<int>()', '.data_ptr<int>()', n_int)],
            CPP_HEADER, '[移植补丁]')

    # ---- 3. cuda_utils.h：std::max/std::min ------------------------------
    patch_file(
        'pointnet2/_ext_src/include/cuda_utils.h',
        [('#include <cmath>', '#include <cmath>\n#include <algorithm>  // [移植补丁] std::max/std::min', 1),
         ('return max(min(1 << pow_2, TOTAL_THREADS), 1);',
          'return std::max(std::min(1 << pow_2, TOTAL_THREADS), 1);', 1),
         ('max(min(opt_n_threads(y), TOTAL_THREADS / x_threads), 1);',
          'std::max(std::min(opt_n_threads(y), TOTAL_THREADS / x_threads), 1);', 1)],
        CPP_HEADER, '[移植补丁]')

    # ---- 4. knn.h：data_ptr / is_cuda / TORCH_CHECK ----------------------
    patch_file(
        'knn/src/knn.h',
        [('ref.data<float>()', 'ref.data_ptr<float>()', 1),
         ('query.data<float>()', 'query.data_ptr<float>()', 1),
         ('idx.data<long>()', 'idx.data_ptr<long>()', 1),
         ('ref.type().is_cuda()', 'ref.is_cuda()', 1),
         ('AT_ERROR("Not compiled with GPU support");',
          'TORCH_CHECK(false, "Not compiled with GPU support");', 1)],
        CPP_HEADER, '[移植补丁]')

    # ---- 5. graspnet_dataset.py：torch._six 已删除 -----------------------
    patch_file(
        'dataset/graspnet_dataset.py',
        [('from torch._six import container_abcs',
          'import collections.abc as container_abcs  # [移植补丁] torch._six 已于 PyTorch 1.9 移除', 1)],
        PY_HEADER, '[移植补丁]')

    # ---- 6. demo.py：torch.load 的 weights_only 默认值变化 ----------------
    patch_file(
        'demo.py',
        [('checkpoint = torch.load(cfgs.checkpoint_path)',
          "checkpoint = torch.load(cfgs.checkpoint_path, map_location='cpu', weights_only=False)  # [移植补丁] 见脚本说明", 1)],
        PY_HEADER, '[移植补丁]')

    # ---- 7. loss_utils.py：torch.cross 显式 dim（消除 PyTorch 2.x 弃用警告）--
    # 张量形状 (B,3)，旧默认 dim 与 linalg.cross 的 dim=-1 等价，显式写出。
    patch_file(
        'utils/loss_utils.py',
        [('axis_z = torch.cross(axis_x, axis_y)',
          'axis_z = torch.cross(axis_x, axis_y, dim=-1)  # [移植补丁] 显式 dim，消除弃用警告', 1)],
        PY_HEADER, '[移植补丁]')

    print('\n全部补丁应用完毕。接下来编译 pointnet2 与 knn 扩展（见 README）。')


if __name__ == '__main__':
    main()
