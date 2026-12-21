#include <torch/extension.h>
torch::Tensor w4a8_g32_split_cuda(torch::Tensor a,torch::Tensor sa,torch::Tensor packed,
    int64_t warps,int64_t mtiles,int64_t splits,bool vector);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("gemm",&w4a8_g32_split_cuda,"Packed G32 W4A8 Split-K integer GEMM (SM86)");
}
