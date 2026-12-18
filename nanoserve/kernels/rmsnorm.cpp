#include <torch/extension.h>

torch::Tensor rmsnorm_cuda(torch::Tensor x, torch::Tensor weight, double eps);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &rmsnorm_cuda, "Fused FP16 RMSNorm (CUDA)");
}
