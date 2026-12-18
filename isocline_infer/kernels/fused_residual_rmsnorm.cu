#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        x += __shfl_down_sync(0xffffffff, x, offset);
    return x;
}

template<int THREADS>
__device__ __forceinline__ float inv_rms(float sum, int width, float eps) {
    constexpr int WARPS = THREADS / 32;
    __shared__ float partial[WARPS];
    __shared__ float result;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    sum = warp_sum(sum);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = lane < WARPS ? partial[lane] : 0.0f;
        total = warp_sum(total);
        if (lane == 0) result = rsqrtf(total / static_cast<float>(width) + eps);
    }
    __syncthreads();
    return result;
}

// Outputs are separate, newly allocated tensors. Neither input is modified.
// Round residual sum to FP16 before reduction, just like torch.add on FP16.
template<int WIDTH, int THREADS>
__global__ void fused_vec(const half2* __restrict__ x,
                          const half2* __restrict__ residual,
                          const half2* __restrict__ weight,
                          half2* __restrict__ summed,
                          half2* __restrict__ normalized, float eps) {
    constexpr int PAIRS = WIDTH / 2;
    constexpr int ITEMS = (PAIRS + THREADS - 1) / THREADS;
    const int tid = threadIdx.x;
    const int64_t base = static_cast<int64_t>(blockIdx.x) * PAIRS;
    float2 values[ITEMS];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int i = tid + j * THREADS;
        if (i < PAIRS) {
            half2 s = __hadd2(x[base + i], residual[base + i]);
            summed[base + i] = s;
            float2 v = __half22float2(s);
            values[j] = v;
            sum += v.x * v.x;
            sum += v.y * v.y;
        } else {
            values[j] = make_float2(0.0f, 0.0f);
        }
    }
    float scale = inv_rms<THREADS>(sum, WIDTH, eps);
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int i = tid + j * THREADS;
        if (i < PAIRS) {
            float2 v = values[j];
            half2 n = __floats2half2_rn(v.x * scale, v.y * scale);
            normalized[base + i] = __hmul2(n, weight[i]);
        }
    }
}

template<int THREADS>
__global__ void fused_scalar(const half* __restrict__ x,
                             const half* __restrict__ residual,
                             const half* __restrict__ weight,
                             half* __restrict__ summed,
                             half* __restrict__ normalized,
                             int width, float eps) {
    const int64_t base = static_cast<int64_t>(blockIdx.x) * width;
    const int tid = threadIdx.x;
    float sum = 0.0f;
    for (int64_t i = tid; i < width; i += THREADS) {
        half s = __float2half_rn(__half2float(x[base + i]) + __half2float(residual[base + i]));
        summed[base + i] = s;
        float v = __half2float(s);
        sum += v * v;
    }
    float scale = inv_rms<THREADS>(sum, width, eps);
    for (int64_t i = tid; i < width; i += THREADS) {
        half n = __float2half_rn(__half2float(summed[base + i]) * scale);
        normalized[base + i] = __float2half_rn(__half2float(n) * __half2float(weight[i]));
    }
}

bool aligned(const void* p) {
    return reinterpret_cast<std::uintptr_t>(p) % alignof(half2) == 0;
}
}  // namespace

std::vector<torch::Tensor> fused_residual_rmsnorm_cuda(
    torch::Tensor x, torch::Tensor residual, torch::Tensor weight, double eps) {
    TORCH_CHECK(x.is_cuda() && residual.is_cuda() && weight.is_cuda(), "CUDA tensors required");
    TORCH_CHECK(x.device() == residual.device() && x.device() == weight.device(), "device mismatch");
    TORCH_CHECK(x.scalar_type() == at::kHalf && residual.scalar_type() == at::kHalf && weight.scalar_type() == at::kHalf, "FP16 required");
    TORCH_CHECK(x.is_contiguous() && residual.is_contiguous() && weight.is_contiguous(), "contiguous tensors required");
    TORCH_CHECK(x.dim() >= 1 && x.sizes() == residual.sizes() && weight.dim() == 1 && x.size(-1) == weight.numel(), "shape mismatch");
    TORCH_CHECK(x.size(-1) > 0 && x.size(-1) <= 2147483647, "invalid width");
    TORCH_CHECK(std::isfinite(eps) && eps > 0 && std::isfinite(static_cast<float>(eps)) && static_cast<float>(eps) > 0, "invalid epsilon");
    c10::cuda::CUDAGuard guard(x.device());
    auto summed = torch::empty_like(x);
    auto normalized = torch::empty_like(x);
    int width = static_cast<int>(x.size(-1));
    int64_t rows = x.numel() / width;
    if (rows == 0) return {summed, normalized};
    TORCH_CHECK(rows <= 2147483647, "too many rows");
    const auto* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
    const auto* rp = reinterpret_cast<const half*>(residual.data_ptr<at::Half>());
    const auto* wp = reinterpret_cast<const half*>(weight.data_ptr<at::Half>());
    auto* sp = reinterpret_cast<half*>(summed.data_ptr<at::Half>());
    auto* np = reinterpret_cast<half*>(normalized.data_ptr<at::Half>());
    auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    unsigned blocks = static_cast<unsigned>(rows);
    float e = static_cast<float>(eps);
    bool vec = width % 2 == 0 && aligned(xp) && aligned(rp) && aligned(wp) && aligned(sp) && aligned(np);
    if (vec && width == 896) {
        fused_vec<896, 128><<<blocks, 128, 0, stream.stream()>>>(reinterpret_cast<const half2*>(xp), reinterpret_cast<const half2*>(rp), reinterpret_cast<const half2*>(wp), reinterpret_cast<half2*>(sp), reinterpret_cast<half2*>(np), e);
    } else if (vec && width == 1536) {
        fused_vec<1536, 128><<<blocks, 128, 0, stream.stream()>>>(reinterpret_cast<const half2*>(xp), reinterpret_cast<const half2*>(rp), reinterpret_cast<const half2*>(wp), reinterpret_cast<half2*>(sp), reinterpret_cast<half2*>(np), e);
    } else if (vec && width == 2048) {
        fused_vec<2048, 128><<<blocks, 128, 0, stream.stream()>>>(reinterpret_cast<const half2*>(xp), reinterpret_cast<const half2*>(rp), reinterpret_cast<const half2*>(wp), reinterpret_cast<half2*>(sp), reinterpret_cast<half2*>(np), e);
    } else if (vec && width == 4096) {
        fused_vec<4096, 256><<<blocks, 256, 0, stream.stream()>>>(reinterpret_cast<const half2*>(xp), reinterpret_cast<const half2*>(rp), reinterpret_cast<const half2*>(wp), reinterpret_cast<half2*>(sp), reinterpret_cast<half2*>(np), e);
    } else {
        fused_scalar<256><<<blocks, 256, 0, stream.stream()>>>(xp, rp, wp, sp, np, width, e);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {summed, normalized};
}
