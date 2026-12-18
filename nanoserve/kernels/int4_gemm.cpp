#include <torch/extension.h>
#include <cstdint>

torch::Tensor int4_gemm_cuda(torch::Tensor x, torch::Tensor packed_weight,
                            torch::Tensor scales, torch::Tensor bias, int64_t group_size);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &int4_gemm_cuda,
          "W4A16 signed groupwise WMMA tiled linear (CUDA FP16, FP32 scales)");
}
