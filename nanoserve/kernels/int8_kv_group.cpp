#include <torch/extension.h>
#include <vector>
torch::Tensor int8_kv_group_decode_cuda(torch::Tensor q, torch::Tensor keys,torch::Tensor values,torch::Tensor ks,torch::Tensor vs,torch::Tensor slots,torch::Tensor valid);
void int8_kv_group_write_cuda(torch::Tensor k,torch::Tensor v,torch::Tensor slots,torch::Tensor keys,torch::Tensor values,torch::Tensor ks,torch::Tensor vs);
std::vector<torch::Tensor> int8_kv_group_gather_cuda(torch::Tensor keys,torch::Tensor values,torch::Tensor ks,torch::Tensor vs,torch::Tensor slots);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
    m.def("decode",&int8_kv_group_decode_cuda);
    m.def("write",&int8_kv_group_write_cuda);
    m.def("gather",&int8_kv_group_gather_cuda);
}
