#include <torch/extension.h>
torch::Tensor native_paged_attention_d128_cuda(torch::Tensor q, torch::Tensor keys,
    torch::Tensor values, torch::Tensor slots, torch::Tensor valid);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &native_paged_attention_d128_cuda, "Native D128 FP32-accumulating split-KV paged decode attention (CUDA)");
}
