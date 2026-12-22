#include <torch/extension.h>

torch::Tensor packed_swiglu_cuda(torch::Tensor packed);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &packed_swiglu_cuda, "Packed gate/up SiLU and multiply (CUDA FP16)");
}
