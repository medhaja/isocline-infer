#include <torch/extension.h>
torch::Tensor int8_kv_decode_cuda(torch::Tensor q, torch::Tensor keys,
    torch::Tensor values, torch::Tensor ks, torch::Tensor vs, torch::Tensor slots, torch::Tensor valid);
void int8_kv_write_cuda(torch::Tensor k, torch::Tensor v, torch::Tensor slots,
    torch::Tensor keys, torch::Tensor values, torch::Tensor ks, torch::Tensor vs);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decode", &int8_kv_decode_cuda, "Fused INT8 KV paged decode");
    m.def("write", &int8_kv_write_cuda, "Fused INT8 quantize and paged scatter");
}
