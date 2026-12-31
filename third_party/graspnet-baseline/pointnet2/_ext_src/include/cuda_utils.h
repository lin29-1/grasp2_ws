// =============================================================================
// [移植补丁] 本文件已被 scripts/patch_graspnet_for_torch2.py 修改，
// 以适配 PyTorch 2.x / CUDA 13：
//   - Tensor.type().is_cuda() -> Tensor.is_cuda()
//   - Tensor.data<T>()        -> Tensor.data_ptr<T>()
//   - 全局 max/min            -> std::max/std::min（见 cuda_utils.h）
//   - AT_ERROR                -> TORCH_CHECK(false, ...)（见 knn.h）
// 原始代码来自 https://github.com/graspnet/graspnet-baseline
// =============================================================================
// Copyright (c) Facebook, Inc. and its affiliates.
// 
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

#ifndef _CUDA_UTILS_H
#define _CUDA_UTILS_H

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>
#include <algorithm>  // [移植补丁] std::max/std::min

#include <cuda.h>
#include <cuda_runtime.h>

#include <vector>

#define TOTAL_THREADS 512

inline int opt_n_threads(int work_size) {
  const int pow_2 = std::log(static_cast<double>(work_size)) / std::log(2.0);

  return std::max(std::min(1 << pow_2, TOTAL_THREADS), 1);
}

inline dim3 opt_block_config(int x, int y) {
  const int x_threads = opt_n_threads(x);
  const int y_threads =
      std::max(std::min(opt_n_threads(y), TOTAL_THREADS / x_threads), 1);
  dim3 block_config(x_threads, y_threads, 1);

  return block_config;
}

#define CUDA_CHECK_ERRORS()                                           \
  do {                                                                \
    cudaError_t err = cudaGetLastError();                             \
    if (cudaSuccess != err) {                                         \
      fprintf(stderr, "CUDA kernel failed : %s\n%s at L:%d in %s\n",  \
              cudaGetErrorString(err), __PRETTY_FUNCTION__, __LINE__, \
              __FILE__);                                              \
      exit(-1);                                                       \
    }                                                                 \
  } while (0)

#endif
