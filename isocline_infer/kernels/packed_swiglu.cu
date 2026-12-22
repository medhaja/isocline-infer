#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {
constexpr int WIDTH = 4864;
constexpr int PAIRS = WIDTH / 2;
constexpr int THREADS = 256;

// Same FP16 intermediate rounding and expf formula as fused_swiglu_v1.
// Read row-strided [gate | up] directly from the combined cuBLAS GEMM.
__global__ void packed_swiglu_vec(const half2* packed, half2* out, int64_t count) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int64_t row = i / PAIRS;
    const int64_t col = i % PAIRS;
    const int64_t off = row * (2 * PAIRS) + col;
    const float2 g = __half22float2(packed[off]);
    const half2 a = __floats2half2_rn(g.x / (1.0f + expf(-g.x)),
                                     g.y / (1.0f + expf(-g.y)));
    out[i] = __hmul2(a, packed[off + PAIRS]);
}
}

torch::Tensor packed_swiglu_cuda(torch::Tensor packed) {
    TORCH_CHECK(packed.is_cuda(), "CUDA tensor required");
    TORCH_CHECK(packed.scalar_type() == at::kHalf && packed.is_contiguous(),
                "Contiguous FP16 required");
    TORCH_CHECK(packed.dim() == 2 && packed.size(1) == 2 * WIDTH
                && packed.size(0) > 0 && packed.size(0) <= 4096,
                "Expected [rows, 9728] with rows 1..4096");
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(packed.data_ptr<at::Half>()) % alignof(half2) == 0,
                "Misaligned packed input");
    c10::cuda::CUDAGuard guard(packed.device());
    auto out = torch::empty({packed.size(0), WIDTH}, packed.options());
    int64_t count = packed.size(0) * PAIRS;
    auto stream = at::cuda::getCurrentCUDAStream(packed.get_device());
    packed_swiglu_vec<<<(count + THREADS - 1) / THREADS, THREADS, 0, stream.stream()>>>(
        reinterpret_cast<const half2*>(packed.data_ptr<at::Half>()),
        reinterpret_cast<half2*>(out.data_ptr<at::Half>()), count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
