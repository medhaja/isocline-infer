#include <torch/extension.h>

torch::Tensor w4a8_native_cuda(torch::Tensor a, torch::Tensor sa,
    torch::Tensor w, torch::Tensor sw, int64_t group_size,
    int64_t warps, int64_t ntiles);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gemm", &w4a8_native_cuda, "Native packed INT4 MMA W4A8 (SM86)");
}
