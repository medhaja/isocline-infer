#include <torch/extension.h>
void fused_graph_metadata_cuda(torch::Tensor flat, torch::Tensor scratch,
    torch::Tensor input, torch::Tensor positions, torch::Tensor writes,
    torch::Tensor last, torch::Tensor slots, torch::Tensor valid, int64_t n);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("update", &fused_graph_metadata_cuda, "Fused graph metadata update (CUDA)");
}
