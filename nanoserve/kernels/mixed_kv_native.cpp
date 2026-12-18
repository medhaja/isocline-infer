#include <torch/extension.h>
#include <vector>
using torch::Tensor;
void mixed_kv_write_cuda(Tensor k,Tensor v,Tensor slots,Tensor keys,Tensor values,Tensor ks,Tensor vs,Tensor vm);
std::vector<Tensor> mixed_kv_gather_cuda(Tensor keys,Tensor values,Tensor ks,Tensor vs,Tensor vm,Tensor slots);
Tensor mixed_kv_decode_cuda(Tensor q,Tensor keys,Tensor values,Tensor ks,Tensor vs,Tensor vm,Tensor slots,Tensor valid);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
    m.def("write",&mixed_kv_write_cuda);
    m.def("gather",&mixed_kv_gather_cuda);
    m.def("decode",&mixed_kv_decode_cuda);
}
