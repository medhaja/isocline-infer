
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>

namespace {

// --------------------------------------------------
// Warp-level reduction
// --------------------------------------------------

__device__ __forceinline__
float warp_reduce_sum(float value) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(
            0xffffffff,
            value,
            offset
        );
    }

    return value;
}


// --------------------------------------------------
// Block-level RMS reduction
// --------------------------------------------------

template<int THREADS>
__device__ __forceinline__
float block_inv_rms(
    float sum,
    int width,
    float eps
) {
    constexpr int WARPS = THREADS / 32;

    __shared__ float warp_sums[WARPS];
    __shared__ float inv_rms;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    sum = warp_reduce_sum(sum);

    if (lane == 0) {
        warp_sums[warp] = sum;
    }

    __syncthreads();

    if (warp == 0) {
        float total = lane < WARPS
            ? warp_sums[lane]
            : 0.0f;

        total = warp_reduce_sum(total);

        if (lane == 0) {
            inv_rms = rsqrtf(
                total / static_cast<float>(width)
                + eps
            );
        }
    }

    __syncthreads();

    return inv_rms;
}


// --------------------------------------------------
// V2: Vectorized, shape-specialized RMSNorm
// --------------------------------------------------

template<int WIDTH, int THREADS>
__global__ void rmsnorm_vectorized_kernel(
    const half2* __restrict__ x,
    const half2* __restrict__ weight,
    half2* __restrict__ out,
    float eps
) {
    static_assert(WIDTH % 2 == 0);
    static_assert(THREADS % 32 == 0);

    constexpr int PAIRS = WIDTH / 2;

    constexpr int ITEMS =
        (PAIRS + THREADS - 1) / THREADS;

    const int tid = threadIdx.x;

    const int64_t base =
        static_cast<int64_t>(blockIdx.x)
        * PAIRS;

    // Keep input values available for the
    // normalization phase.
    float2 values[ITEMS];

    float sum = 0.0f;

    // Phase 1: Vectorized input loads and
    // FP32 sum-of-squares accumulation.

    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        const int i = tid + j * THREADS;

        if (i < PAIRS) {
            const half2 packed = x[base + i];

            const float2 v =
                __half22float2(packed);

            values[j] = v;

            sum += v.x * v.x;
            sum += v.y * v.y;
        } else {
            values[j] = make_float2(
                0.0f,
                0.0f
            );
        }
    }

    // Phase 2: Compute inverse RMS.

    const float inv_rms =
        block_inv_rms<THREADS>(
            sum,
            WIDTH,
            eps
        );

    // Phase 3: Normalize and apply weights.

    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        const int i = tid + j * THREADS;

        if (i < PAIRS) {
            const float2 v = values[j];

            // Preserve Isocline Infer's original
            // cast-before-weight semantics.

            const half2 normalized =
                __floats2half2_rn(
                    v.x * inv_rms,
                    v.y * inv_rms
                );

            const half2 w = weight[i];

            out[base + i] =
                __hmul2(normalized, w);
        }
    }
}


// --------------------------------------------------
// Scalar fallback for unsupported or unaligned
// shapes.
// --------------------------------------------------

template<int THREADS>
__global__ void rmsnorm_scalar_kernel(
    const half* __restrict__ x,
    const half* __restrict__ weight,
    half* __restrict__ out,
    int width,
    float eps
) {
    const int64_t base =
        static_cast<int64_t>(blockIdx.x)
        * width;

    const int tid = threadIdx.x;

    float sum = 0.0f;

    for (
        int64_t i = tid;
        i < width;
        i += THREADS
    ) {
        const float v =
            __half2float(x[base + i]);

        sum += v * v;
    }

    const float inv_rms =
        block_inv_rms<THREADS>(
            sum,
            width,
            eps
        );

    for (
        int64_t i = tid;
        i < width;
        i += THREADS
    ) {
        const half normalized =
            __float2half_rn(
                __half2float(x[base + i])
                * inv_rms
            );

        out[base + i] =
            __float2half_rn(
                __half2float(normalized)
                * __half2float(weight[i])
            );
    }
}


// --------------------------------------------------
// Alignment checking
// --------------------------------------------------

bool aligned_for_half2(const void* ptr) {
    return (
        reinterpret_cast<std::uintptr_t>(ptr)
        % alignof(half2)
    ) == 0;
}

} // namespace


// --------------------------------------------------
// PyTorch CUDA wrapper
// --------------------------------------------------

torch::Tensor rmsnorm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    double eps
) {
    TORCH_CHECK(
        x.is_cuda() && weight.is_cuda(),
        "CUDA tensors required"
    );

    TORCH_CHECK(
        x.device() == weight.device(),
        "device mismatch"
    );

    TORCH_CHECK(
        x.scalar_type() == at::kHalf &&
        weight.scalar_type() == at::kHalf,
        "FP16 required"
    );

    TORCH_CHECK(
        x.is_contiguous() &&
        weight.is_contiguous(),
        "contiguous tensors required"
    );

    TORCH_CHECK(
        x.dim() >= 1 &&
        weight.dim() == 1 &&
        x.size(-1) == weight.numel(),
        "shape mismatch"
    );

    TORCH_CHECK(
        x.size(-1) > 0 &&
        x.size(-1) <= 2147483647,
        "invalid width"
    );

    TORCH_CHECK(
        std::isfinite(eps) &&
        eps > 0 &&
        std::isfinite(static_cast<float>(eps)) &&
        static_cast<float>(eps) > 0,
        "invalid epsilon"
    );

    c10::cuda::CUDAGuard guard(x.device());

    auto out = torch::empty_like(x);

    const int width =
        static_cast<int>(x.size(-1));

    const int64_t rows =
        x.numel() / width;

    if (rows == 0) {
        return out;
    }

    TORCH_CHECK(
        rows <= 2147483647,
        "too many rows"
    );

    auto stream =
        at::cuda::getCurrentCUDAStream(
            x.get_device()
        );

    const auto* x_ptr =
        reinterpret_cast<const half*>(
            x.data_ptr<at::Half>()
        );

    const auto* w_ptr =
        reinterpret_cast<const half*>(
            weight.data_ptr<at::Half>()
        );

    auto* out_ptr =
        reinterpret_cast<half*>(
            out.data_ptr<at::Half>()
        );

    const bool vectorizable =
        width % 2 == 0 &&
        aligned_for_half2(x_ptr) &&
        aligned_for_half2(w_ptr) &&
        aligned_for_half2(out_ptr);

    const unsigned blocks =
        static_cast<unsigned>(rows);

    const float epsilon =
        static_cast<float>(eps);

    if (vectorizable && width == 896) {

        rmsnorm_vectorized_kernel<896, 128>
            <<<blocks, 128, 0, stream.stream()>>>(
                reinterpret_cast<const half2*>(x_ptr),
                reinterpret_cast<const half2*>(w_ptr),
                reinterpret_cast<half2*>(out_ptr),
                epsilon
            );

    } else if (vectorizable && width == 1536) {

        rmsnorm_vectorized_kernel<1536, 128>
            <<<blocks, 128, 0, stream.stream()>>>(
                reinterpret_cast<const half2*>(x_ptr),
                reinterpret_cast<const half2*>(w_ptr),
                reinterpret_cast<half2*>(out_ptr),
                epsilon
            );

    } else if (vectorizable && width == 2048) {

        rmsnorm_vectorized_kernel<2048, 128>
            <<<blocks, 128, 0, stream.stream()>>>(
                reinterpret_cast<const half2*>(x_ptr),
                reinterpret_cast<const half2*>(w_ptr),
                reinterpret_cast<half2*>(out_ptr),
                epsilon
            );

    } else if (vectorizable && width == 4096) {

        rmsnorm_vectorized_kernel<4096, 256>
            <<<blocks, 256, 0, stream.stream()>>>(
                reinterpret_cast<const half2*>(x_ptr),
                reinterpret_cast<const half2*>(w_ptr),
                reinterpret_cast<half2*>(out_ptr),
                epsilon
            );

    } else {

        rmsnorm_scalar_kernel<256>
            <<<blocks, 256, 0, stream.stream()>>>(
                x_ptr,
                w_ptr,
                out_ptr,
                width,
                epsilon
            );
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
