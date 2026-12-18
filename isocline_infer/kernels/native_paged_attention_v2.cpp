#include <torch/extension.h>
torch::Tensor native_paged_attention_v2_cuda(torch::Tensor q, torch::Tensor keys,
    torch::Tensor values, torch::Tensor slots, torch::Tensor valid);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &native_paged_attention_v2_cuda, "Native split-KV paged decode attention (CUDA)");
}
