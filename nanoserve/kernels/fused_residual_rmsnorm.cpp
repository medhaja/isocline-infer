#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> fused_residual_rmsnorm_cuda(
    torch::Tensor x, torch::Tensor residual, torch::Tensor weight, double eps);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &fused_residual_rmsnorm_cuda,
          "Fused residual addition and RMSNorm (CUDA, FP16)");
}
