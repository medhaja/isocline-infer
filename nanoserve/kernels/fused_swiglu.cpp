#include <torch/extension.h>

torch::Tensor fused_swiglu_cuda(torch::Tensor gate, torch::Tensor up);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &fused_swiglu_cuda, "Fused SiLU and multiply (CUDA, FP16)");
}
