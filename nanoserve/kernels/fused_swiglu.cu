#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>

namespace {
constexpr int THREADS = 256;

__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

__global__ void swiglu_vec(const half2* gate, const half2* up,
                           half2* __restrict__ out, int64_t count) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (; i < count; i += stride) {
        float2 g = __half22float2(gate[i]);
        // Match the separate FP16 SiLU output's intermediate rounding.
        half2 a = __floats2half2_rn(silu(g.x), silu(g.y));
        out[i] = __hmul2(a, up[i]);
    }
}

__global__ void swiglu_scalar(const half* gate, const half* up,
                              half* __restrict__ out, int64_t count) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (; i < count; i += stride) {
        half a = __float2half_rn(silu(__half2float(gate[i])));
        out[i] = __float2half_rn(__half2float(a) * __half2float(up[i]));
    }
}

bool aligned(const void* ptr) {
    return reinterpret_cast<std::uintptr_t>(ptr) % alignof(half2) == 0;
}

int blocks_for(int64_t n) {
    return static_cast<int>(std::min<int64_t>(1 + (n - 1) / THREADS, 65535));
}
}  // namespace

torch::Tensor fused_swiglu_cuda(torch::Tensor gate, torch::Tensor up) {
    TORCH_CHECK(gate.is_cuda() && up.is_cuda(), "CUDA tensors required");
    TORCH_CHECK(gate.device() == up.device(), "device mismatch");
    TORCH_CHECK(gate.scalar_type() == at::kHalf && up.scalar_type() == at::kHalf,
                "FP16 required");
    TORCH_CHECK(gate.is_contiguous() && up.is_contiguous(), "contiguous tensors required");
    TORCH_CHECK(gate.sizes() == up.sizes(), "shape mismatch");
    c10::cuda::CUDAGuard guard(gate.device());
    auto out = torch::empty_like(gate);
    int64_t n = gate.numel();
    if (n == 0) return out;
    const auto* g = reinterpret_cast<const half*>(gate.data_ptr<at::Half>());
    const auto* u = reinterpret_cast<const half*>(up.data_ptr<at::Half>());
    auto* o = reinterpret_cast<half*>(out.data_ptr<at::Half>());
    auto stream = at::cuda::getCurrentCUDAStream(gate.get_device());
    if (n % 2 == 0 && aligned(g) && aligned(u) && aligned(o)) {
        swiglu_vec<<<blocks_for(n / 2), THREADS, 0, stream.stream()>>>(
            reinterpret_cast<const half2*>(g), reinterpret_cast<const half2*>(u),
            reinterpret_cast<half2*>(o), n / 2);
    } else {
        swiglu_scalar<<<blocks_for(n), THREADS, 0, stream.stream()>>>(g, u, o, n);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
