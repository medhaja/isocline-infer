#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>

namespace {
constexpr int WARPS = 4;
constexpr int THREADS = WARPS * 32;

// Match the reference's FP32 dequantization followed by FP16 rounding.
__device__ __forceinline__ float dequant(int8_t q, float s) {
    return __half2float(__float2half_rn(static_cast<float>(q) * s));
}

// One warp computes one output channel for one activation row.
// A CTA processes four adjacent output channels. No full FP weight buffer.
template<bool VEC>
__global__ void w8a16_gemv(const half* __restrict__ x,
                           const int8_t* __restrict__ qweight,
                           const float* __restrict__ scales,
                           const half* __restrict__ bias,
                           half* __restrict__ out,
                           int k, int n) {
    const int lane = threadIdx.x & 31;
    const int64_t col = static_cast<int64_t>(blockIdx.x) * WARPS + (threadIdx.x >> 5);
    const int64_t row = blockIdx.y;
    // All lanes of each warp take the same branch.
    if (col >= n) return;
    const half* a = x + row * k;
    const int8_t* w = qweight + col * k;
    const float s = scales[col];
    float sum = 0.0f;
    if constexpr (VEC) {
        const char4* w4 = reinterpret_cast<const char4*>(w);
        const half2* a2 = reinterpret_cast<const half2*>(a);
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        for (int i = lane; i < k / 4; i += 32) {
            const char4 q = w4[i];
            const float2 p = __half22float2(a2[2 * i]);
            const float2 r = __half22float2(a2[2 * i + 1]);
            s0 = fmaf(p.x, dequant(static_cast<int8_t>(q.x), s), s0);
            s1 = fmaf(p.y, dequant(static_cast<int8_t>(q.y), s), s1);
            s2 = fmaf(r.x, dequant(static_cast<int8_t>(q.z), s), s2);
            s3 = fmaf(r.y, dequant(static_cast<int8_t>(q.w), s), s3);
        }
        sum = (s0 + s1) + (s2 + s3);
    } else {
        for (int64_t i = lane; i < k; i += 32)
            sum = fmaf(__half2float(a[i]), dequant(w[i], s), sum);
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane == 0) {
        if (bias != nullptr) sum += __half2float(bias[col]);
        out[row * n + col] = __float2half_rn(sum);
    }
}

bool aligned4(const void* ptr) {
    return reinterpret_cast<std::uintptr_t>(ptr) % 4 == 0;
}
}  // namespace

torch::Tensor int8_gemv_cuda(torch::Tensor x, torch::Tensor qweight,
                            torch::Tensor scales, torch::Tensor bias) {
    TORCH_CHECK(x.is_cuda() && qweight.is_cuda() && scales.is_cuda() && bias.is_cuda(),
                "all tensors must be CUDA tensors");
    TORCH_CHECK(x.device() == qweight.device() && x.device() == scales.device() &&
                x.device() == bias.device(), "device mismatch");
    TORCH_CHECK(x.scalar_type() == at::kHalf && qweight.scalar_type() == at::kChar &&
                scales.scalar_type() == at::kFloat && bias.scalar_type() == at::kHalf,
                "expected FP16 x/bias, INT8 qweight, FP32 scales");
    TORCH_CHECK(x.is_contiguous() && qweight.is_contiguous() &&
                scales.is_contiguous() && bias.is_contiguous(), "contiguous tensors required");
    TORCH_CHECK(x.dim() == 2 && qweight.dim() == 2 && scales.dim() == 1 && bias.dim() == 1,
                "expected 2D x/qweight and 1D scales/bias");
    const int64_t m = x.size(0), k = x.size(1), n = qweight.size(0);
    TORCH_CHECK(k > 0 && n > 0 && qweight.size(1) == k && scales.numel() == n &&
                (bias.numel() == 0 || bias.numel() == n), "shape mismatch");
    TORCH_CHECK(m <= 65535 && k <= INT_MAX && n <= INT_MAX, "shape exceeds launch limits");
    c10::cuda::CUDAGuard guard(x.device());
    auto out = torch::empty({m, n}, x.options());
    if (m == 0) return out;
    const auto* a = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
    const auto* w = qweight.data_ptr<int8_t>();
    const auto* s = scales.data_ptr<float>();
    const auto* b = bias.numel() ? reinterpret_cast<const half*>(bias.data_ptr<at::Half>()) : nullptr;
    auto* o = reinterpret_cast<half*>(out.data_ptr<at::Half>());
    const dim3 grid(static_cast<unsigned>((n + WARPS - 1) / WARPS), static_cast<unsigned>(m));
    auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    if (k % 4 == 0 && aligned4(a) && aligned4(w)) {
        w8a16_gemv<true><<<grid, THREADS, 0, stream.stream()>>>(a, w, s, b, o, static_cast<int>(k), static_cast<int>(n));
    } else {
        w8a16_gemv<false><<<grid, THREADS, 0, stream.stream()>>>(a, w, s, b, o, static_cast<int>(k), static_cast<int>(n));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
