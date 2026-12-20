#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
// Compact four bytes' low nibbles into the bottom 16 bits.
__device__ __forceinline__ uint32_t compact4(uint32_t x) {
    return (x & 15u) | ((x >> 4) & 0xf0u) |
           ((x >> 8) & 0xf00u) | ((x >> 12) & 0xf000u);
}

// Each activation byte is exactly lo_unsigned + 16*hi_signed.
// Pack each A fragment once, rather than once per output warp.
__global__ void pack_a(const int8_t* a, uint32_t* dst, int m, int k) {
    int lane = threadIdx.x & 31;
    int tile = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int kt = k / 64, mt = (m + 15) / 16;
    if (tile >= mt * kt) return;
    int r = tile / kt * 16 + (lane >> 2);
    int c = tile % kt * 64 + (lane & 3) * 8;
    uint32_t lo[4], hi[4];
    #pragma unroll
    for (int i=0; i<4; ++i) {
        int row = r + (i & 1) * 8;
        int col = c + (i >> 1) * 32;
        uint2 bytes = make_uint2(0,0);
        if (row < m)
            bytes = *reinterpret_cast<const uint2*>(a + row*k + col);
        lo[i] = compact4(bytes.x) | (compact4(bytes.y) << 16);
        hi[i] = compact4(bytes.x >> 4) | (compact4(bytes.y >> 4) << 16);
    }
    uint32_t* p = dst + (tile*32 + lane)*8;
    *reinterpret_cast<uint4*>(p) = make_uint4(lo[0],lo[1],lo[2],lo[3]);
    *reinterpret_cast<uint4*>(p+4) = make_uint4(hi[0],hi[1],hi[2],hi[3]);
}

template<bool HIGH>
__device__ __forceinline__ void im4(int (&d)[4], uint4 a, uint2 w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (HIGH) {
        asm volatile("mma.sync.aligned.m16n8k64.row.col.satfinite.s32.s4.s4.s32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3])
            : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(w.x),"r"(w.y));
    } else {
        asm volatile("mma.sync.aligned.m16n8k64.row.col.satfinite.s32.u4.s4.s32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3])
            : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(w.x),"r"(w.y));
    }
#else
    asm volatile("trap;");
#endif
}

// NG adjacent output tiles per warp. Each K iteration reuses A for every
// output tile. Groupwise arithmetic follows the V1 scale/accumulate order.
template<int WARPS, int NG, int G>
__global__ void gemm(const uint32_t* a, const float* sa, const uint32_t* w,
    const float* sw, __half* y, int m, int n, int k) {
    int lane = threadIdx.x & 31;
    int wi = blockIdx.x * WARPS + (threadIdx.x >> 5);
    int nt = n/8, kt = k/64, nw = (nt+NG-1)/NG;
    if (wi >= ((m+15)/16)*nw) return;
    int mi = wi/nw, ni = (wi%nw)*NG;
    int row = mi*16 + (lane >> 2), col = (lane & 3)*2;
    constexpr int STEPS = G == 128 ? 2 : 1;
    int per_group = G == 0 ? kt : STEPS;
    int groups = kt/per_group;
    float f[NG][4] = {};
    #pragma unroll 1
    for (int gi=0; gi<groups; ++gi) {
        int lo[NG][4] = {}, hi[NG][4] = {};
        #pragma unroll 1
        for (int s=0; s<per_group; ++s) {
            int ki=gi*per_group+s;
            const uint32_t* ap = a + ((mi*kt+ki)*32+lane)*8;
            uint4 al=*reinterpret_cast<const uint4*>(ap);
            uint4 ah=*reinterpret_cast<const uint4*>(ap+4);
            #pragma unroll
            for (int j=0; j<NG; ++j) {
                if (ni+j < nt) {
                    const uint32_t* wp = w + (((ni+j)*kt+ki)*32+lane)*2;
                    uint2 b=*reinterpret_cast<const uint2*>(wp);
                    im4<false>(lo[j],al,b);
                    im4<true>(hi[j],ah,b);
                }
            }
        }
        #pragma unroll
        for (int j=0; j<NG; ++j) {
            if (ni+j < nt) {
                int nc=(ni+j)*8+col;
                float ws0=sw[gi*n+nc], ws1=sw[gi*n+nc+1];
                #pragma unroll
                for (int i=0; i<4; ++i) {
                    float d=float(lo[j][i]+16*hi[j][i]);
                    if constexpr (G == 0) f[j][i] = d;
                    else f[j][i] += d * ((i&1) ? ws1 : ws0);
                }
            }
        }
    }
    #pragma unroll
    for (int j=0; j<NG; ++j) {
        if (ni+j < nt) {
            int nc=(ni+j)*8+col;
            #pragma unroll
            for (int i=0; i<4; ++i) {
                int r=row+(i>>1)*8, c=nc+(i&1);
                if (r<m) {
                    float v=f[j][i]*sa[r];
                    if constexpr (G == 0) v*=sw[c];
                    y[r*n+c]=__float2half_rn(v);
                }
            }
        }
    }
}

// V3: one warp owns both 16-row fragments. Load B once for both
// row tiles while preserving V2's integer accumulation and scaling order.
// M in [17,32], with zero-filled A fragments for ragged rows.
template<int WARPS, int NG, int G>
__global__ void gemm_reuse_m32(const uint32_t* a, const float* sa,
    const uint32_t* w, const float* sw, __half* y, int m, int n, int k) {
    const int lane = threadIdx.x & 31;
    const int wi = blockIdx.x * WARPS + (threadIdx.x >> 5);
    const int nt = n/8, kt = k/64;
    const int ni = wi*NG;
    if (ni >= nt) return;
    const int row = lane >> 2, col = (lane & 3)*2;
    constexpr int STEPS = G == 128 ? 2 : 1;
    const int per_group = G == 0 ? kt : STEPS;
    const int groups = kt/per_group;
    float f[2][NG][4] = {};
    #pragma unroll 1
    for (int gi=0; gi<groups; ++gi) {
        int lo[2][NG][4] = {}, hi[2][NG][4] = {};
        #pragma unroll 1
        for (int s=0; s<per_group; ++s) {
            const int ki=gi*per_group+s;
            const uint32_t* ap0 = a + (ki*32+lane)*8;
            const uint32_t* ap1 = ap0 + kt*32*8;
            const uint4 al0=*reinterpret_cast<const uint4*>(ap0);
            const uint4 ah0=*reinterpret_cast<const uint4*>(ap0+4);
            const uint4 al1=*reinterpret_cast<const uint4*>(ap1);
            const uint4 ah1=*reinterpret_cast<const uint4*>(ap1+4);
            #pragma unroll
            for (int j=0; j<NG; ++j) {
                if (ni+j < nt) {
                    const uint32_t* wp = w + (((ni+j)*kt+ki)*32+lane)*2;
                    const uint2 b=*reinterpret_cast<const uint2*>(wp);
                    // Reuse the same B register fragment, no second L2/DRAM load.
                    im4<false>(lo[0][j],al0,b);
                    im4<true>(hi[0][j],ah0,b);
                    im4<false>(lo[1][j],al1,b);
                    im4<true>(hi[1][j],ah1,b);
                }
            }
        }
        #pragma unroll
        for (int j=0; j<NG; ++j) {
            if (ni+j < nt) {
                const int nc=(ni+j)*8+col;
                const float ws0=sw[gi*n+nc], ws1=sw[gi*n+nc+1];
                #pragma unroll
                for (int t=0; t<2; ++t) {
                    #pragma unroll
                    for (int i=0; i<4; ++i) {
                        const float d=float(lo[t][j][i]+16*hi[t][j][i]);
                        if constexpr (G == 0) f[t][j][i] = d;
                        else f[t][j][i] += d * ((i&1) ? ws1 : ws0);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int j=0; j<NG; ++j) {
        if (ni+j < nt) {
            const int nc=(ni+j)*8+col;
            #pragma unroll
            for (int t=0; t<2; ++t) {
                #pragma unroll
                for (int i=0; i<4; ++i) {
                    const int r=row+t*16+(i>>1)*8, c=nc+(i&1);
                    if (r<m) {
                        float v=f[t][j][i]*sa[r];
                        if constexpr (G == 0) v*=sw[c];
                        y[r*n+c]=__float2half_rn(v);
                    }
                }
            }
        }
    }
}

template<int WARPS, int NG>
void launch_reuse(int group, const uint32_t* a,const float* sa,const uint32_t* w,
    const float* sw,__half* y,int m,int n,int k,cudaStream_t stream) {
    const int count=(n/8+NG-1)/NG;
    const int grid=(count+WARPS-1)/WARPS;
    if (group==0) gemm_reuse_m32<WARPS,NG,0><<<grid,WARPS*32,0,stream>>>(a,sa,w,sw,y,m,n,k);
    else if (group==64) gemm_reuse_m32<WARPS,NG,64><<<grid,WARPS*32,0,stream>>>(a,sa,w,sw,y,m,n,k);
    else gemm_reuse_m32<WARPS,NG,128><<<grid,WARPS*32,0,stream>>>(a,sa,w,sw,y,m,n,k);
}

template<int WARPS, int NG>
void launch(int group, const uint32_t* a,const float* sa,const uint32_t* w,
    const float* sw,__half* y,int m,int n,int k,cudaStream_t stream) {
    int count=((m+15)/16)*((n/8+NG-1)/NG);
    int grid=(count+WARPS-1)/WARPS;
    if (group==0) gemm<WARPS,NG,0><<<grid,WARPS*32,0,stream>>>(a,sa,w,sw,y,m,n,k);
    else if (group==64) gemm<WARPS,NG,64><<<grid,WARPS*32,0,stream>>>(a,sa,w,sw,y,m,n,k);
    else gemm<WARPS,NG,128><<<grid,WARPS*32,0,stream>>>(a,sa,w,sw,y,m,n,k);
}
}

torch::Tensor w4a8_native_cuda(torch::Tensor a,torch::Tensor sa,
    torch::Tensor w,torch::Tensor sw,int64_t group_size,int64_t warps,int64_t ntiles,int64_t reuse_m) {
    TORCH_CHECK(a.is_cuda() && a.is_contiguous() && a.dim()==2 &&
        a.scalar_type()==at::kChar, "Expected contiguous CUDA INT8 A");
    for (const auto& t : {sa,w,sw})
        TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.device()==a.device(),
                    "Native W4A8 tensors must be contiguous and on the same CUDA device");
    c10::cuda::CUDAGuard guard(a.device());
    auto prop=at::cuda::getDeviceProperties(a.get_device());
    TORCH_CHECK(prop->major==8 && prop->minor==6, "Native W4A8 only validated for SM86");
    int64_t m=a.size(0),k=a.size(1);
    TORCH_CHECK(m>0 && m<=32 && k>0 && k<=4864 && k%64==0,
        "Only decode M<=32 and aligned K<=4864 supported");
    TORCH_CHECK(w.scalar_type()==at::kInt && w.dim()==4 && w.size(0)>0 &&
        w.size(0)<=32768 && w.size(1)==k/64 && w.size(2)==32 && w.size(3)==2,
        "Invalid prepacked B fragments");
    int64_t n=w.size(0)*8;
    TORCH_CHECK(group_size==0 || group_size==64 || group_size==128,"Invalid group size");
    int64_t g=group_size ? group_size : k;
    TORCH_CHECK(k%g==0 && sw.scalar_type()==at::kFloat && sw.dim()==2 &&
        sw.size(0)==k/g && sw.size(1)==n && sa.scalar_type()==at::kFloat &&
        sa.numel()==m, "Invalid scales");
    TORCH_CHECK(reuse_m==1 || (reuse_m==2 && m>=17), "M reuse requires 17<=M<=32");
    TORCH_CHECK((warps==4 && (ntiles==1 || ntiles==2 || ntiles==4)) ||
        (warps==8 && (ntiles==2 || (reuse_m==2 && ntiles==1))),"Unsupported warp tile");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(a.data_ptr())%8==0 &&
        reinterpret_cast<uintptr_t>(w.data_ptr())%8==0, "Unaligned fragments");
    auto ap=torch::empty({(m+15)/16,k/64,32,8},a.options().dtype(at::kInt));
    auto y=torch::empty({m,n},a.options().dtype(at::kHalf));
    auto stream=at::cuda::getCurrentCUDAStream(a.get_device()).stream();
    int packs=((m+15)/16)*(k/64)*32;
    auto p=reinterpret_cast<uint32_t*>(ap.data_ptr<int32_t>());
    pack_a<<<(packs+127)/128,128,0,stream>>>(a.data_ptr<int8_t>(),p,m,k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto wp=reinterpret_cast<const uint32_t*>(w.data_ptr<int32_t>());
    auto yp=reinterpret_cast<__half*>(y.data_ptr<at::Half>());
    if (reuse_m==2) {
        if (warps==8 && ntiles==1) launch_reuse<8,1>(group_size,p,sa.data_ptr<float>(),wp,sw.data_ptr<float>(),yp,m,n,k,stream);
        else if (warps==8) launch_reuse<8,2>(group_size,p,sa.data_ptr<float>(),wp,sw.data_ptr<float>(),yp,m,n,k,stream);
        else if (ntiles==4) launch_reuse<4,4>(group_size,p,sa.data_ptr<float>(),wp,sw.data_ptr<float>(),yp,m,n,k,stream);
        else if (ntiles==2) launch_reuse<4,2>(group_size,p,sa.data_ptr<float>(),wp,sw.data_ptr<float>(),yp,m,n,k,stream);
        else launch_reuse<4,1>(group_size,p,sa.data_ptr<float>(),wp,sw.data_ptr<float>(),yp,m,n,k,stream);
    }
    else if (warps==8) launch<8,2>(group_size,p,sa.data_ptr<float>(),wp,sw.data_ptr<float>(),yp,m,n,k,stream);
    else if (ntiles==4) launch<4,4>(group_size,p,sa.data_ptr<float>(),wp,sw.data_ptr<float>(),yp,m,n,k,stream);
    else if (ntiles==2) launch<4,2>(group_size,p,sa.data_ptr<float>(),wp,sw.data_ptr<float>(),yp,m,n,k,stream);
    else launch<4,1>(group_size,p,sa.data_ptr<float>(),wp,sw.data_ptr<float>(),yp,m,n,k,stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
