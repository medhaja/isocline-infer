#include <torch/extension.h>
torch::Tensor w4a8_g32_cuda(torch::Tensor a,torch::Tensor sa,torch::Tensor packed,
    int64_t warps,int64_t ntiles,int64_t mtiles,bool vector);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("gemm",&w4a8_g32_cuda,"Packed G32 W4A8 integer GEMM (SM86)");
}
