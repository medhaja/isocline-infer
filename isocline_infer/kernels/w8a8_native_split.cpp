#include <torch/extension.h>
torch::Tensor w8a8_native_split_cuda(torch::Tensor a,torch::Tensor sa,torch::Tensor w,
    torch::Tensor sw,int64_t m,int64_t k,int64_t warps,int64_t mtiles,int64_t splits,bool vector);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("gemm",&w8a8_native_split_cuda,"Native W8A8 integer accumulation (SM86)");
}
