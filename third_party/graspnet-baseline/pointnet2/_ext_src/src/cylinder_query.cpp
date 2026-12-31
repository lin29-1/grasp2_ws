// =============================================================================
// [移植补丁] 本文件已被 scripts/patch_graspnet_for_torch2.py 修改，
// 以适配 PyTorch 2.x / CUDA 13：
//   - Tensor.type().is_cuda() -> Tensor.is_cuda()
//   - Tensor.data<T>()        -> Tensor.data_ptr<T>()
//   - 全局 max/min            -> std::max/std::min（见 cuda_utils.h）
//   - AT_ERROR                -> TORCH_CHECK(false, ...)（见 knn.h）
// 原始代码来自 https://github.com/graspnet/graspnet-baseline
// =============================================================================
// Author: chenxi-wang

#include "cylinder_query.h"
#include "utils.h"

void query_cylinder_point_kernel_wrapper(int b, int n, int m, float radius, float hmin, float hmax,
                                     int nsample, const float *new_xyz,
                                     const float *xyz, const float *rot, int *idx);

at::Tensor cylinder_query(at::Tensor new_xyz, at::Tensor xyz, at::Tensor rot, const float radius, const float hmin, const float hmax,
                      const int nsample) {
  CHECK_CONTIGUOUS(new_xyz);
  CHECK_CONTIGUOUS(xyz);
  CHECK_CONTIGUOUS(rot);
  CHECK_IS_FLOAT(new_xyz);
  CHECK_IS_FLOAT(xyz);
  CHECK_IS_FLOAT(rot);

  if (new_xyz.is_cuda()) {
    CHECK_CUDA(xyz);
    CHECK_CUDA(rot);
  }

  at::Tensor idx =
      torch::zeros({new_xyz.size(0), new_xyz.size(1), nsample},
                   at::device(new_xyz.device()).dtype(at::ScalarType::Int));

  if (new_xyz.is_cuda()) {
    query_cylinder_point_kernel_wrapper(xyz.size(0), xyz.size(1), new_xyz.size(1),
                                    radius, hmin, hmax, nsample, new_xyz.data_ptr<float>(),
                                    xyz.data_ptr<float>(), rot.data_ptr<float>(), idx.data_ptr<int>());
  } else {
    TORCH_CHECK(false, "CPU not supported");
  }

  return idx;
}
