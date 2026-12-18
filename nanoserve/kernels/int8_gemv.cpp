#include <torch/extension.h>

torch::Tensor int8_gemv_cuda(torch::Tensor x, torch::Tensor qweight,
                            torch::Tensor scales, torch::Tensor bias);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &int8_gemv_cuda,
          "W8A16 warp-parallel linear (CUDA FP16, FP32 scales)");
}
