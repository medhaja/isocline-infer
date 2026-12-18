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

__device__ __forceinline__ int signed_nibble(unsigned int v) {
    return static_cast<int>(v ^ 8u) - 8;
}

// A tile: [M,K] row major. B tile: [K,N] column major, equivalent
// to the stored [N,K] rows. Eight half elements of padding reduce
// shared-memory bank conflicts. All WMMA pointers are 32-byte aligned
// at the accessed offsets (row groups start at multiples of 16).
// Each warp owns a 16x16 output fragment; four warps share A.
template<int GROUP, bool VEC, bool SPLIT>
__global__ void w4a16_wmma(const half* __restrict__ x,
    const uint8_t* __restrict__ packed_weight, const float* __restrict__ scales,
    const half* __restrict__ bias, half* __restrict__ out,
    float* __restrict__ partial, int64_t m, int64_t k, int64_t n, int64_t groups) {
    __shared__ __align__(32) half a[TM * STRIDE];
    __shared__ __align__(32) half b[TN * STRIDE];
    __shared__ __align__(32) float c[WARPS * 256];
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int64_t row0 = static_cast<int64_t>(blockIdx.y) * TM;
    const int64_t col0 = static_cast<int64_t>(blockIdx.x) * TN;
    wmma::fragment<wmma::accumulator,16,16,16,float> acc;
    wmma::fill_fragment(acc, 0.0f);
    const int64_t tiles = (k + TK - 1) / TK;
    const int64_t begin = SPLIT ? (tiles * blockIdx.z / gridDim.z) * TK : 0;
    const int64_t end = SPLIT ? (tiles * (blockIdx.z + 1) / gridDim.z) * TK : k;
    for (int64_t kk = begin; kk < end; kk += TK) {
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
                    const int64_t cidx = col0 + col;
                    const int64_t idx = kk + j;
                    const uint8_t* src = packed_weight + cidx * groups * (GROUP/2) + idx/2;
                    const unsigned int q0 = src[0], q1 = src[1];
                    const float s = scales[cidx * groups + idx / GROUP];
                    u = __floats2half2_rn(signed_nibble(q0 & 15u)*s, signed_nibble(q0 >> 4u)*s);
                    v = __floats2half2_rn(signed_nibble(q1 & 15u)*s, signed_nibble(q1 >> 4u)*s);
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
                half v = __float2half_rn(0.f);
                if (col0+col<n && kk+j<k) {
                    const int64_t cidx = col0 + col;
                    const int64_t idx = kk + j;
                    const unsigned int q = packed_weight[cidx * groups * (GROUP/2) + idx/2];
                    const unsigned int nibble = (idx & 1) ? (q >> 4u) : (q & 15u);
                    v = __float2half_rn(static_cast<float>(signed_nibble(nibble)) *
                                        scales[cidx * groups + idx/GROUP]);
                }
                b[col*STRIDE+j]=v;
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
            if constexpr (SPLIT) {
                partial[(static_cast<int64_t>(blockIdx.z)*m+r)*n+col] = v;
            } else {
                if(bias) v+=__half2float(bias[col]);
                out[r*n+col]=__float2half_rn(v);
            }
        }
    }
}
// One thread per output; contiguous reads in every split plane.
// No atomics: fixed split order, FP32 sum, bias applied only once.
__global__ void reduce_splits(const float* __restrict__ partial,
    const half* __restrict__ bias, half* __restrict__ out,
    int64_t m, int64_t n, int splits) {
    const int64_t elements = m*n;
    for (int64_t i = static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
         i < elements; i += static_cast<int64_t>(blockDim.x)*gridDim.x) {
        float sum = 0.f;
        for (int split = 0; split < splits; ++split)
            sum += partial[static_cast<int64_t>(split)*elements+i];
        if (bias) sum += __half2float(bias[i%n]);
        out[i] = __float2half_rn(sum);
    }
}
bool aligned4(const void* ptr) {
    return reinterpret_cast<std::uintptr_t>(ptr) % 4 == 0;
}
template<int GROUP>
void launch(dim3 grid,cudaStream_t stream,const half* a,const uint8_t* w,const float* s,
            const half* b,half* o,float* p,int64_t m,int64_t k,int64_t n,int64_t groups) {
    const bool vec = k%4 == 0 && aligned4(a);
    if (grid.z == 1) {
        if (vec)
            w4a16_wmma<GROUP,true,false><<<grid,THREADS,0,stream>>>(a,w,s,b,o,nullptr,m,k,n,groups);
        else
            w4a16_wmma<GROUP,false,false><<<grid,THREADS,0,stream>>>(a,w,s,b,o,nullptr,m,k,n,groups);
    } else {
        if (vec)
            w4a16_wmma<GROUP,true,true><<<grid,THREADS,0,stream>>>(a,w,s,b,o,p,m,k,n,groups);
        else
            w4a16_wmma<GROUP,false,true><<<grid,THREADS,0,stream>>>(a,w,s,b,o,p,m,k,n,groups);
    }
}
}  // namespace
torch::Tensor int4_gemm_splitk_cuda(torch::Tensor x, torch::Tensor packed_weight,
                            torch::Tensor scales, torch::Tensor bias, int64_t group_size, int64_t requested_splits) {
    TORCH_CHECK(requested_splits >= 0 && requested_splits <= 32,
                "split_k must be in [0,32]; 0 selects automatically");
    TORCH_CHECK(x.is_cuda() && packed_weight.is_cuda() && scales.is_cuda() && bias.is_cuda(),
                "all tensors must be CUDA tensors");
    TORCH_CHECK(x.device() == packed_weight.device() && x.device() == scales.device() &&
                x.device() == bias.device(), "device mismatch");
    TORCH_CHECK(x.scalar_type() == at::kHalf && packed_weight.scalar_type() == at::kByte &&
                scales.scalar_type() == at::kFloat && bias.scalar_type() == at::kHalf,
                "expected FP16 x/bias, uint8 packed_weight, FP32 scales");
    TORCH_CHECK(x.is_contiguous() && packed_weight.is_contiguous() &&
                scales.is_contiguous() && bias.is_contiguous(), "contiguous tensors required");
    TORCH_CHECK(x.dim() == 2 && packed_weight.dim() == 2 && scales.dim() == 2 && bias.dim() == 1,
                "expected 2D x/packed_weight/scales and 1D bias");
    const int64_t m = x.size(0), k = x.size(1), n = packed_weight.size(0);
    TORCH_CHECK(group_size == 32 || group_size == 64 || group_size == 128, "invalid group_size");
    TORCH_CHECK(k > 0 && n > 0 && k <= INT_MAX && n <= INT_MAX, "invalid K/N");
    const int64_t groups = (k + group_size - 1)/group_size;
    TORCH_CHECK(packed_weight.size(1) == groups * (group_size/2) &&
                scales.size(0) == n && scales.size(1) == groups &&
                (bias.numel() == 0 || bias.numel() == n), "shape mismatch");
    TORCH_CHECK(m <= 65535LL * TM && k <= INT_MAX && n <= INT_MAX, "shape exceeds launch limits");
    c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(at::cuda::getDeviceProperties(x.get_device())->major >= 7, "WMMA requires SM70 or newer");
    auto out = torch::empty({m, n}, x.options());
    if (m == 0) return out;
    const auto* a = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
    const auto* w = packed_weight.data_ptr<uint8_t>();
    const auto* s = scales.data_ptr<float>();
    const auto* b = bias.numel() ? reinterpret_cast<const half*>(bias.data_ptr<at::Half>()) : nullptr;
    auto* o = reinterpret_cast<half*>(out.data_ptr<at::Half>());
    const int64_t tiles = (k + TK - 1)/TK;
    const int64_t ctas = ((n+TN-1)/TN)*((m+TM-1)/TM);
    const int64_t elements = m*n;
    constexpr int64_t workspace_limit = 64LL*1024*1024;
    const int64_t max_by_memory = workspace_limit/(4*elements);
    int64_t splits = requested_splits;
    if (splits == 0) {
        const int64_t target = 4LL*at::cuda::getDeviceProperties(x.get_device())->multiProcessorCount;
        splits = 1;
        while (splits < 32 && splits*ctas < target &&
               splits*2 <= tiles && splits*2 <= max_by_memory)
            splits *= 2;
    }
    if (splits > tiles) splits = tiles;
    TORCH_CHECK(splits == 1 || splits <= max_by_memory,
                "split_k workspace exceeds 64 MiB; use fewer splits or auto");
    const dim3 grid(static_cast<unsigned>((n+TN-1)/TN),
                    static_cast<unsigned>((m+TM-1)/TM),
                    static_cast<unsigned>(splits));
    auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    // No workspace on the single-split path.
    torch::Tensor workspace;
    float* p = nullptr;
    if (splits > 1) {
        workspace = torch::empty({splits,m,n}, x.options().dtype(at::kFloat));
        p = workspace.data_ptr<float>();
    }
    switch (group_size) {
        case 32: launch<32>(grid,stream.stream(),a,w,s,b,o,p,m,k,n,groups); break;
        case 64: launch<64>(grid,stream.stream(),a,w,s,b,o,p,m,k,n,groups); break;
        case 128: launch<128>(grid,stream.stream(),a,w,s,b,o,p,m,k,n,groups); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (splits > 1) {
        const int64_t blocks = (elements + 255)/256;
        const unsigned reduction_blocks = static_cast<unsigned>(blocks > 65535 ? 65535 : blocks);
        reduce_splits<<<reduction_blocks,256,0,stream.stream()>>>(p,b,o,m,n,static_cast<int>(splits));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}
