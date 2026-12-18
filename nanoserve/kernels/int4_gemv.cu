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

__device__ __forceinline__ int signed_nibble(unsigned int v) {
    return static_cast<int>(v ^ 8u) - 8;
}

__device__ __forceinline__ float dequant(int q, float scale) {
    // Preserve reference semantics: FP32 scale multiply, round to FP16.
    return __half2float(__float2half_rn(static_cast<float>(q) * scale));
}

// One warp per activation row/output channel. One byte contains two weights.
// All supported group sizes are even, so each byte uses a single group scale.
template<int GROUP, bool VEC>
__global__ void w4a16_gemv(const half* __restrict__ x,
                          const uint8_t* __restrict__ packed_weight,
                          const float* __restrict__ scales,
                          const half* __restrict__ bias,
                          half* __restrict__ out,
                          int64_t k, int64_t n, int64_t groups) {
    const int lane = threadIdx.x & 31;
    const int64_t col = static_cast<int64_t>(blockIdx.x) * WARPS + (threadIdx.x >> 5);
    const int64_t row = blockIdx.y;
    if (col >= n) return;
    const half* a = x + row * k;
    const uint8_t* w = packed_weight + col * groups * (GROUP / 2);
    const float* s = scales + col * groups;
    const int64_t pairs = (k + 1) / 2;
    float s0 = 0.0f, s1 = 0.0f;
    for (int64_t i = lane; i < pairs; i += 32) {
        const unsigned int byte = static_cast<unsigned int>(w[i]);
        const float scale = s[i / (GROUP / 2)];
        const float q0 = dequant(signed_nibble(byte & 15u), scale);
        if constexpr (VEC) {
            const float2 v = __half22float2(reinterpret_cast<const half2*>(a)[i]);
            const float q1 = dequant(signed_nibble(byte >> 4u), scale);
            s0 = fmaf(v.x, q0, s0);
            s1 = fmaf(v.y, q1, s1);
        } else {
            const int64_t j = 2 * i;
            s0 = fmaf(__half2float(a[j]), q0, s0);
            if (j + 1 < k) {
                const float q1 = dequant(signed_nibble(byte >> 4u), scale);
                s1 = fmaf(__half2float(a[j + 1]), q1, s1);
            }
        }
    }
    float sum = s0 + s1;
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane == 0) {
        if (bias != nullptr) sum += __half2float(bias[col]);
        out[row * n + col] = __float2half_rn(sum);
    }
}

template<int GROUP>
void launch(const dim3 grid, cudaStream_t stream,
            const half* a, const uint8_t* w, const float* s,
            const half* b, half* o, int64_t k, int64_t n, int64_t groups) {
    if (k % 2 == 0 && reinterpret_cast<std::uintptr_t>(a) % 4 == 0)
        w4a16_gemv<GROUP, true><<<grid, THREADS, 0, stream>>>(a,w,s,b,o,k,n,groups);
    else
        w4a16_gemv<GROUP, false><<<grid, THREADS, 0, stream>>>(a,w,s,b,o,k,n,groups);
}
}  // namespace

torch::Tensor int4_gemv_cuda(torch::Tensor x, torch::Tensor packed_weight,
                            torch::Tensor scales, torch::Tensor bias, int64_t group_size) {
    TORCH_CHECK(group_size == 32 || group_size == 64 || group_size == 128,
                "group_size must be 32, 64 or 128");
    TORCH_CHECK(x.is_cuda() && packed_weight.is_cuda() && scales.is_cuda() && bias.is_cuda(),
                "all tensors must be CUDA tensors");
    TORCH_CHECK(x.device() == packed_weight.device() && x.device() == scales.device() &&
                x.device() == bias.device(), "device mismatch");
    TORCH_CHECK(x.scalar_type() == at::kHalf && packed_weight.scalar_type() == at::kByte &&
                scales.scalar_type() == at::kFloat && bias.scalar_type() == at::kHalf,
                "expected FP16 x/bias, uint8 packed weights, FP32 scales");
    TORCH_CHECK(x.is_contiguous() && packed_weight.is_contiguous() &&
                scales.is_contiguous() && bias.is_contiguous(), "contiguous tensors required");
    TORCH_CHECK(x.dim() == 2 && packed_weight.dim() == 2 && scales.dim() == 2 && bias.dim() == 1,
                "expected 2D x/packed_weight/scales and 1D bias");
    const int64_t m = x.size(0), k = x.size(1), n = packed_weight.size(0);
    TORCH_CHECK(k > 0 && n > 0 && m <= 65535 && k <= INT_MAX && n <= INT_MAX,
                "shape exceeds launch limits or is empty");
    const int64_t groups = (k + group_size - 1) / group_size;
    TORCH_CHECK(packed_weight.size(1) == groups * (group_size / 2) &&
                scales.size(0) == n && scales.size(1) == groups &&
                (bias.numel() == 0 || bias.numel() == n), "shape mismatch");
    c10::cuda::CUDAGuard guard(x.device());
    auto out = torch::empty({m, n}, x.options());
    if (m == 0) return out;
    const auto* a = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
    const auto* w = packed_weight.data_ptr<uint8_t>();
    const auto* s = scales.data_ptr<float>();
    const auto* b = bias.numel() ? reinterpret_cast<const half*>(bias.data_ptr<at::Half>()) : nullptr;
    auto* o = reinterpret_cast<half*>(out.data_ptr<at::Half>());
    const dim3 grid(static_cast<unsigned>((n + WARPS - 1) / WARPS), static_cast<unsigned>(m));
    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    switch (group_size) {
        case 32: launch<32>(grid, stream.stream(), a,w,s,b,o,k,n,groups); break;
        case 64: launch<64>(grid, stream.stream(), a,w,s,b,o,k,n,groups); break;
        case 128: launch<128>(grid, stream.stream(), a,w,s,b,o,k,n,groups); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
