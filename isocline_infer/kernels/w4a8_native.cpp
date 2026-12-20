#include <torch/extension.h>

torch::Tensor w4a8_native_cuda(torch::Tensor a, torch::Tensor sa,
    torch::Tensor w, torch::Tensor sw, int64_t group_size,
    int64_t warps, int64_t ntiles, int64_t reuse_m);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gemm", &w4a8_native_cuda, "Native packed INT4 MMA W4A8 (SM86)",
        pybind11::arg("a"), pybind11::arg("sa"), pybind11::arg("w"), pybind11::arg("sw"),
        pybind11::arg("group_size"), pybind11::arg("warps"), pybind11::arg("ntiles"),
        pybind11::arg("reuse_m")=1);
}
