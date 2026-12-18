#include <torch/extension.h>
#include <cstdint>

torch::Tensor int8_gemm_splitk_cuda(torch::Tensor x, torch::Tensor qweight,
                            torch::Tensor scales, torch::Tensor bias, int64_t split_k);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &int8_gemm_splitk_cuda,
          "W8A16 WMMA split-K linear (CUDA FP16, FP32 scales)");
}
