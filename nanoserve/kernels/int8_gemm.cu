#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>

#include <mma.h>

namespace {
namespace wmma = nvcuda::wmma;
constexpr int TM = 16, TN = 64, TK = 64, STRIDE = 72;
constexpr int WARPS = 4, THREADS = 128;

// A tile: [M,K] row major. B tile: [K,N] column major, equivalent
// to the stored [N,K] rows. Eight half elements of padding reduce
// shared-memory bank conflicts. All WMMA pointers are 32-byte aligned
// at the accessed offsets (row groups start at multiples of 16).
// Each warp owns a 16x16 output fragment; four warps share A.
template<bool VEC>
__global__ void w8a16_wmma(const half* __restrict__ x,
    const int8_t* __restrict__ qweight, const float* __restrict__ scales,
    const half* __restrict__ bias, half* __restrict__ out,
    int64_t m, int64_t k, int64_t n) {
    __shared__ __align__(32) half a[TM * STRIDE];
    __shared__ __align__(32) half b[TN * STRIDE];
    __shared__ __align__(32) float c[WARPS * 256];
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int64_t row0 = static_cast<int64_t>(blockIdx.y) * TM;
    const int64_t col0 = static_cast<int64_t>(blockIdx.x) * TN;
    wmma::fragment<wmma::accumulator,16,16,16,float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int64_t kk = 0; kk < k; kk += TK) {
        if constexpr (VEC) {
            // K divisible by four and aligned global pointers. Tail
            // of final K tile is zero filled, never read out of range.
            for (int i = t; i < TM * TK / 4; i += THREADS) {
                int r = i / (TK/4), j = (i % (TK/4))*4;
                half2 u = __float2half2_rn(0.f), v = u;
                if (row0+r < m && kk+j+3 < k) {
                    const half2* p = reinterpret_cast<const half2*>(x+(row0+r)*k+kk+j);
                    u=p[0]; v=p[1];
                }
                half2* dst = reinterpret_cast<half2*>(a+r*STRIDE+j);
                dst[0]=u; dst[1]=v;
            }
            for (int i = t; i < TN * TK / 4; i += THREADS) {
                int col = i / (TK/4), j = (i % (TK/4))*4;
                half2 u = __float2half2_rn(0.f), v = u;
                if (col0+col < n && kk+j+3 < k) {
                    char4 q = *reinterpret_cast<const char4*>(qweight+(col0+col)*k+kk+j);
                    float s = scales[col0+col];
                    u=__floats2half2_rn(static_cast<int8_t>(q.x)*s,static_cast<int8_t>(q.y)*s);
                    v=__floats2half2_rn(static_cast<int8_t>(q.z)*s,static_cast<int8_t>(q.w)*s);
                }
                half2* dst = reinterpret_cast<half2*>(b+col*STRIDE+j);
                dst[0]=u; dst[1]=v;
            }
        } else {
            for (int i=t; i<TM*TK; i+=THREADS) {
                int r=i/TK, j=i%TK;
                a[r*STRIDE+j]=(row0+r<m && kk+j<k) ? x[(row0+r)*k+kk+j] : __float2half_rn(0.f);
            }
            for (int i=t; i<TN*TK; i+=THREADS) {
                int col=i/TK, j=i%TK;
                b[col*STRIDE+j]=(col0+col<n && kk+j<k) ? __float2half_rn(static_cast<float>(qweight[(col0+col)*k+kk+j])*scales[col0+col]) : __float2half_rn(0.f);
            }
        }
        __syncthreads();
        #pragma unroll
        for(int j=0;j<TK;j+=16) {
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> af;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> bf;
            wmma::load_matrix_sync(af,a+j,STRIDE);
            wmma::load_matrix_sync(bf,b+warp*16*STRIDE+j,STRIDE);
            wmma::mma_sync(acc,af,bf,acc);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(c+warp*256,acc,16,wmma::mem_row_major);
    __syncwarp();
    for(int i=lane;i<256;i+=32) {
        int64_t r=row0+i/16, col=col0+warp*16+i%16;
        if(r<m && col<n) {
            float v=c[warp*256+i];
            if(bias) v+=__half2float(bias[col]);
            out[r*n+col]=__float2half_rn(v);
        }
    }
}
bool aligned4(const void* ptr) {
    return reinterpret_cast<std::uintptr_t>(ptr) % 4 == 0;
}
}  // namespace
torch::Tensor int8_gemm_cuda(torch::Tensor x, torch::Tensor qweight,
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
    TORCH_CHECK(m <= 65535LL * TM && k <= INT_MAX && n <= INT_MAX, "shape exceeds launch limits");
    c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(at::cuda::getDeviceProperties(x.get_device())->major >= 7, "WMMA requires SM70 or newer");
    auto out = torch::empty({m, n}, x.options());
    if (m == 0) return out;
    const auto* a = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
    const auto* w = qweight.data_ptr<int8_t>();
    const auto* s = scales.data_ptr<float>();
    const auto* b = bias.numel() ? reinterpret_cast<const half*>(bias.data_ptr<at::Half>()) : nullptr;
    auto* o = reinterpret_cast<half*>(out.data_ptr<at::Half>());
    const dim3 grid(static_cast<unsigned>((n + TN - 1) / TN), static_cast<unsigned>((m + TM - 1) / TM));
    auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    if (k % 4 == 0 && aligned4(a) && aligned4(w)) {
        w8a16_wmma<true><<<grid, THREADS, 0, stream.stream()>>>(a, w, s, b, o, m, k, n);
    } else {
        w8a16_wmma<false><<<grid, THREADS, 0, stream.stream()>>>(a, w, s, b, o, m, k, n);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
