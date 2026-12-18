#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdint>
#include <climits>

namespace {
namespace wmma = nvcuda::wmma;
constexpr int TK=64, STRIDE=72, WARPS=4, THREADS=128;

__device__ __forceinline__ int signed_nibble(unsigned int v) {
    return static_cast<int>((v & 15u) ^ 8u)-8;
}

// Four warps. WM/WN are warp-grid dimensions, RM/RN are 16x16
// output fragments per warp in M/N. Tiles share decoded weights in
// shared memory; multi-fragment warps additionally reuse A or B
// fragments in registers. No persistent dequantized weight or workspace.
template<int GROUP, int WM, int WN, int RM, int RN, bool VEC>
__global__ void w4a16_multi_tile(const half* __restrict__ x,
    const uint8_t* __restrict__ packed_weight, const float* __restrict__ scales,
    const half* __restrict__ bias, half* __restrict__ out,
    int64_t m, int64_t k, int64_t n, int64_t groups) {
    static_assert(WM*WN==WARPS,"exactly four warps");
    constexpr int TM=16*WM*RM, TN=16*WN*RN;
    __shared__ __align__(32) half a[TM*STRIDE];
    __shared__ __align__(32) half b[TN*STRIDE];
    // One private 16x16 FP32 output tile per warp; reused serially
    // across that warp's accumulator fragments in the epilogue.
    __shared__ __align__(32) float c[WARPS*256];

    const int t=threadIdx.x, warp=t/32, lane=t%32;
    const int wm=warp/WN, wn=warp%WN;
    const int64_t row0=static_cast<int64_t>(blockIdx.y)*TM;
    const int64_t col0=static_cast<int64_t>(blockIdx.x)*TN;

    using Acc=wmma::fragment<wmma::accumulator,16,16,16,float>;
    using AFrag=wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major>;
    using BFrag=wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major>;
    Acc acc[RM][RN];
    #pragma unroll
    for (int r=0;r<RM;++r) {
        #pragma unroll
        for (int q=0;q<RN;++q) wmma::fill_fragment(acc[r][q],0.f);
    }

    for (int64_t kk=0;kk<k;kk+=TK) {
        if constexpr (VEC) {
            // 8 FP16 activations / 128b per vector. K and input pointer
            // alignment checked by host. STRIDE=72 halves is 16B aligned.
            for (int i=t;i<TM*TK/8;i+=THREADS) {
                const int r=i/(TK/8), j=(i%(TK/8))*8;
                uint4 v=make_uint4(0u,0u,0u,0u);
                if (row0+r<m && kk+j+7<k) {
                    const auto* src=reinterpret_cast<const uint4*>(x+(row0+r)*k+kk+j);
                    v=*src;
                }
                *reinterpret_cast<uint4*>(a+r*STRIDE+j)=v;
            }
            // A single aligned 32-bit packed load supplies 8 signed
            // nibbles; one group scale supplies all 8. Group sizes
            // 32/64/128 and j multiples of 8 guarantee no crossing.
            for (int i=t;i<TN*TK/8;i+=THREADS) {
                const int col=i/(TK/8), j=(i%(TK/8))*8;
                half2 h0=__float2half2_rn(0.f), h1=h0, h2=h0, h3=h0;
                if (col0+col<n && kk+j+7<k) {
                    const int64_t cidx=col0+col, idx=kk+j;
                    const auto* src=reinterpret_cast<const uint32_t*>(
                        packed_weight+cidx*groups*(GROUP/2)+idx/2);
                    const uint32_t q=*src;
                    const float s=scales[cidx*groups+idx/GROUP];
                    h0=__floats2half2_rn(signed_nibble(q)*s,signed_nibble(q>>4)*s);
                    h1=__floats2half2_rn(signed_nibble(q>>8)*s,signed_nibble(q>>12)*s);
                    h2=__floats2half2_rn(signed_nibble(q>>16)*s,signed_nibble(q>>20)*s);
                    h3=__floats2half2_rn(signed_nibble(q>>24)*s,signed_nibble(q>>28)*s);
                }
                half2* dst=reinterpret_cast<half2*>(b+col*STRIDE+j);
                dst[0]=h0; dst[1]=h1; dst[2]=h2; dst[3]=h3;
            }
        } else {
            // Arbitrary K tails or unaligned storage offsets; same
            // semantic layout and FP16 dequant rounding as reference.
            for (int i=t;i<TM*TK;i+=THREADS) {
                const int r=i/TK, j=i%TK;
                a[r*STRIDE+j]=(row0+r<m && kk+j<k)
                    ? x[(row0+r)*k+kk+j] : __float2half_rn(0.f);
            }
            for (int i=t;i<TN*TK;i+=THREADS) {
                const int col=i/TK,j=i%TK;
                half v=__float2half_rn(0.f);
                if (col0+col<n && kk+j<k) {
                    const int64_t cidx=col0+col,idx=kk+j;
                    const unsigned q=packed_weight[cidx*groups*(GROUP/2)+idx/2];
                    v=__float2half_rn(signed_nibble((idx&1)?q>>4:q)*scales[cidx*groups+idx/GROUP]);
                }
                b[col*STRIDE+j]=v;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int j=0;j<TK;j+=16) {
            AFrag af[RM];
            BFrag bf[RN];
            #pragma unroll
            for (int r=0;r<RM;++r)
                wmma::load_matrix_sync(af[r],a+(wm*RM+r)*16*STRIDE+j,STRIDE);
            #pragma unroll
            for (int q=0;q<RN;++q)
                wmma::load_matrix_sync(bf[q],b+(wn*RN+q)*16*STRIDE+j,STRIDE);
            #pragma unroll
            for (int r=0;r<RM;++r) {
                #pragma unroll
                for (int q=0;q<RN;++q)
                    wmma::mma_sync(acc[r][q],af[r],bf[q],acc[r][q]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r=0;r<RM;++r) {
        #pragma unroll
        for (int q=0;q<RN;++q) {
            wmma::store_matrix_sync(c+warp*256,acc[r][q],16,wmma::mem_row_major);
            __syncwarp();
            for (int i=lane;i<256;i+=32) {
                const int64_t ri=row0+(wm*RM+r)*16+i/16;
                const int64_t ci=col0+(wn*RN+q)*16+i%16;
                if (ri<m && ci<n) {
                    float v=c[warp*256+i];
                    if (bias) v+=__half2float(bias[ci]);
                    out[ri*n+ci]=__float2half_rn(v);
                }
            }
            // Prevent one lane overwriting a previous fragment before
            // other lanes finish reading the warp-private shared tile.
            __syncwarp();
        }
    }
}

template<int GROUP,int WM,int WN,int RM,int RN>
void launch_tile(cudaStream_t stream,const half* a,const uint8_t* w,const float* s,
                 const half* b,half* o,int64_t m,int64_t k,int64_t n,int64_t groups) {
    constexpr int TM=16*WM*RM,TN=16*WN*RN;
    const dim3 grid(static_cast<unsigned>((n+TN-1)/TN),
                    static_cast<unsigned>((m+TM-1)/TM));
    const bool vec=(k%8==0 &&
        reinterpret_cast<std::uintptr_t>(a)%16==0 &&
        reinterpret_cast<std::uintptr_t>(w)%4==0);
    if (vec)
        w4a16_multi_tile<GROUP,WM,WN,RM,RN,true><<<grid,THREADS,0,stream>>>(a,w,s,b,o,m,k,n,groups);
    else
        w4a16_multi_tile<GROUP,WM,WN,RM,RN,false><<<grid,THREADS,0,stream>>>(a,w,s,b,o,m,k,n,groups);
}

template<int GROUP>
void launch(int64_t tile,cudaStream_t stream,const half* a,const uint8_t* w,const float* s,
            const half* b,half* o,int64_t m,int64_t k,int64_t n,int64_t groups) {
    switch(tile) {
        case 0: launch_tile<GROUP,1,4,1,1>(stream,a,w,s,b,o,m,k,n,groups); break; // 16x64
        case 1: launch_tile<GROUP,2,2,1,1>(stream,a,w,s,b,o,m,k,n,groups); break; // 32x32
        case 2: launch_tile<GROUP,1,4,2,1>(stream,a,w,s,b,o,m,k,n,groups); break; // 32x64
        case 3: launch_tile<GROUP,1,4,1,2>(stream,a,w,s,b,o,m,k,n,groups); break; // 16x128
    }
}
} // namespace

torch::Tensor int4_tensor_tiled_cuda(torch::Tensor x,torch::Tensor packed_weight,
    torch::Tensor scales,torch::Tensor bias,int64_t group_size,int64_t tile) {
    TORCH_CHECK(tile>=0 && tile<=3,"invalid WMMA tile");
    TORCH_CHECK(x.is_cuda() && packed_weight.is_cuda() && scales.is_cuda() && bias.is_cuda(),
                "all tensors must be CUDA tensors");
    TORCH_CHECK(x.device()==packed_weight.device() && x.device()==scales.device() &&
                x.device()==bias.device(),"device mismatch");
    TORCH_CHECK(x.scalar_type()==at::kHalf && packed_weight.scalar_type()==at::kByte &&
                scales.scalar_type()==at::kFloat && bias.scalar_type()==at::kHalf,
                "expected FP16 x/bias, uint8 packed weights, FP32 scales");
    TORCH_CHECK(x.is_contiguous() && packed_weight.is_contiguous() &&
                scales.is_contiguous() && bias.is_contiguous(),"contiguous tensors required");
    TORCH_CHECK(x.dim()==2 && packed_weight.dim()==2 && scales.dim()==2 && bias.dim()==1,
                "expected 2D x/packed/scales, 1D bias");
    TORCH_CHECK(group_size==32 || group_size==64 || group_size==128,"invalid group size");
    const int64_t m=x.size(0),k=x.size(1),n=packed_weight.size(0);
    TORCH_CHECK(k>0 && n>0 && k<=INT_MAX && n<=INT_MAX,"invalid K/N");
    const int64_t groups=(k+group_size-1)/group_size;
    TORCH_CHECK(packed_weight.size(1)==groups*(group_size/2) &&
                scales.size(0)==n && scales.size(1)==groups &&
                (bias.numel()==0 || bias.numel()==n),"shape mismatch");
    TORCH_CHECK(m<=65535LL*16,"shape exceeds launch limits");
    c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(at::cuda::getDeviceProperties(x.get_device())->major>=7,"WMMA requires SM70 or newer");
    auto out=torch::empty({m,n},x.options());
    if(m==0)return out;
    const auto* a=reinterpret_cast<const half*>(x.data_ptr<at::Half>());
    const auto* w=packed_weight.data_ptr<uint8_t>();
    const auto* s=scales.data_ptr<float>();
    const auto* b=bias.numel()?reinterpret_cast<const half*>(bias.data_ptr<at::Half>()):nullptr;
    auto* o=reinterpret_cast<half*>(out.data_ptr<at::Half>());
    auto stream=at::cuda::getCurrentCUDAStream(x.get_device());
    switch(group_size) {
        case 32: launch<32>(tile,stream.stream(),a,w,s,b,o,m,k,n,groups);break;
        case 64: launch<64>(tile,stream.stream(),a,w,s,b,o,m,k,n,groups);break;
        case 128: launch<128>(tile,stream.stream(),a,w,s,b,o,m,k,n,groups);break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
