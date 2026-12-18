#include <torch/extension.h>
#include <cstdint>

torch::Tensor int4_tensor_tiled_cuda(torch::Tensor x, torch::Tensor packed_weight,
    torch::Tensor scales, torch::Tensor bias, int64_t group_size, int64_t tile);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &int4_tensor_tiled_cuda,
          "W4A16 multi-fragment WMMA GEMM with vectorized packed loads");
}
