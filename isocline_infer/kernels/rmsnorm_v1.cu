#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cmath>

namespace {
constexpr int THREADS = 256;

__global__ void rmsnorm_kernel(const half* x, const half* weight, half* out, int width, float eps) {
    const int64_t base = static_cast<int64_t>(blockIdx.x) * width;
    const int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < width; i += blockDim.x) {
        float v = __half2float(x[base + i]);
        sum += v * v;
    }
    // Reduce within each warp, then combine the eight warp sums.
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    __shared__ float warp_sums[THREADS / 32];
    __shared__ float inv_rms;
    if ((tid & 31) == 0) warp_sums[tid / 32] = sum;
    __syncthreads();
    if (tid < 32) {
        float total = tid < THREADS / 32 ? warp_sums[tid] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1)
            total += __shfl_down_sync(0xffffffff, total, offset);
        if (tid == 0) inv_rms = rsqrtf(total / width + eps);
    }
    __syncthreads();
    for (int i = tid; i < width; i += blockDim.x) {
        // Preserve Isocline Infer's cast-before-weight-multiply semantics.
        half normalized = __float2half_rn(__half2float(x[base + i]) * inv_rms);
        out[base + i] = __float2half_rn(__half2float(normalized) * __half2float(weight[i]));
    }
}
}

torch::Tensor rmsnorm_cuda(torch::Tensor x, torch::Tensor weight, double eps) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "CUDA tensors required");
    TORCH_CHECK(x.device() == weight.device(), "device mismatch");
    TORCH_CHECK(x.scalar_type() == at::kHalf && weight.scalar_type() == at::kHalf, "FP16 required");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(), "contiguous tensors required");
    TORCH_CHECK(x.dim() >= 1 && weight.dim() == 1 && x.size(-1) == weight.numel(), "shape mismatch");
    TORCH_CHECK(x.size(-1) > 0 && x.size(-1) <= 2147483647, "invalid width");
    TORCH_CHECK(std::isfinite(eps) && eps > 0 && std::isfinite(static_cast<float>(eps)) && static_cast<float>(eps) > 0, "invalid epsilon");
    c10::cuda::CUDAGuard guard(x.device());
    auto out = torch::empty_like(x);
    int width = static_cast<int>(x.size(-1));
    int64_t rows = x.numel() / width;
    if (rows == 0) return out;
    TORCH_CHECK(rows <= 2147483647, "too many rows");
    auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    rmsnorm_kernel<<<static_cast<unsigned>(rows), THREADS, 0, stream.stream()>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(weight.data_ptr<at::Half>()),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()), width, static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
