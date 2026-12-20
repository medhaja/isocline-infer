#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
// Four signed nibbles -> four signed bytes. The multiply cannot carry
// between byte lanes: each input lane is either 0 or 8, times 30 <= 240.
__device__ __forceinline__ uint32_t expand4(uint32_t v) {
    uint32_t b=(v&0xfu)|((v&0xf0u)<<4)|((v&0xf00u)<<8)|((v&0xf000u)<<12);
    return b|((b&0x08080808u)*30u);
}

__device__ __forceinline__ void im8(int (&d)[4],uint2 a,uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k16.row.col.satfinite.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3])
        : "r"(a.x),"r"(a.y),"r"(b));
#else
    asm volatile("trap;");
#endif
}

// Coalesced A fragment layout: [M/16 ceil,K/16,32] of uint2.
// Padding never reads outside the original dynamic INT8 matrix.
__global__ void pack_a(const int8_t* a,uint2* dst,int m,int k) {
    int index=blockIdx.x*blockDim.x+threadIdx.x;
    int lane=index&31, tile=index>>5, kt=k/16;
    if (tile>=((m+15)/16)*kt) return;
    int row=(tile/kt)*16+(lane>>2);
    int col=(tile%kt)*16+(lane&3)*4;
    uint2 v=make_uint2(0,0);
    if (row<m) v.x=*reinterpret_cast<const uint32_t*>(a+row*k+col);
    if (row+8<m) v.y=*reinterpret_cast<const uint32_t*>(a+(row+8)*k+col);
    dst[index]=v;
}

// Weight tile: 64 bytes of packed nibbles followed by eight FP32 scales.
// 96 bytes = three aligned 32-byte sectors; no expanded weights in VRAM.
// MT=2 computes both M16 row tiles using one loaded weight fragment.
template<int WARPS,int NG,int MT>
__global__ void mma_g16(const uint2* a,const float* sa,const uint32_t* w,
    __half* y,int m,int n,int k) {
    int lane=threadIdx.x&31;
    int wi=blockIdx.x*WARPS+(threadIdx.x>>5);
    int nt=n/8,kt=k/16,nw=(nt+NG-1)/NG;
    int mi=(wi/nw)*MT,ni=(wi%nw)*NG;
    if (mi>=(m+15)/16) return;
    int row=mi*16+(lane>>2),col=(lane&3)*2;
    float f[MT][NG][4]={};
    #pragma unroll 1
    for (int gi=0; gi<kt; ++gi) {
        uint2 av[MT];
        #pragma unroll
        for (int t=0;t<MT;++t)
            av[t]=a[((mi+t)*kt+gi)*32+lane];
        #pragma unroll
        for (int j=0;j<NG;++j) {
            if (ni+j<nt) {
                const uint32_t* wp=w+((ni+j)*kt+gi)*24;
                uint32_t b=expand4(reinterpret_cast<const uint16_t*>(wp)[lane]);
                float s0=__uint_as_float(wp[16+col]),s1=__uint_as_float(wp[17+col]);
                #pragma unroll
                for (int t=0;t<MT;++t) {
                    int d[4]={};
                    im8(d,av[t],b);
                    #pragma unroll
                    for (int i=0;i<4;++i)
                        f[t][j][i]+=float(d[i])*((i&1)?s1:s0);
                }
            }
        }
    }
    #pragma unroll
    for (int j=0;j<NG;++j) {
        if (ni+j<nt) {
            int nc=(ni+j)*8+col;
            #pragma unroll
            for (int t=0;t<MT;++t) {
                #pragma unroll
                for (int i=0;i<4;++i) {
                    int r=row+t*16+(i>>1)*8;
                    if (r<m) y[r*n+nc+(i&1)]=__float2half_rn(f[t][j][i]*sa[r]);
                }
            }
        }
    }
}

// Single-row specialization: four lanes compute each 16-element dot
// with DP4A then reduce integers before applying the G16 scale.
template<int WARPS,int NG>
__global__ void vector_g16(const int8_t* a,const float* sa,const uint32_t* w,
    __half* y,int n,int k) {
    int lane=threadIdx.x&31;
    int wi=blockIdx.x*WARPS+(threadIdx.x>>5);
    int nt=n/8,kt=k/16,ni=wi*NG;
    if (ni>=nt) return;
    int col=lane>>2;
    float f[NG]={};
    #pragma unroll 1
    for (int gi=0;gi<kt;++gi) {
        int av=int(*reinterpret_cast<const uint32_t*>(a+gi*16+(lane&3)*4));
        #pragma unroll
        for (int j=0;j<NG;++j) {
            if (ni+j<nt) {
                const uint32_t* wp=w+((ni+j)*kt+gi)*24;
                int b=int(expand4(reinterpret_cast<const uint16_t*>(wp)[lane]));
                int d=__dp4a(av,b,0);
                d+=__shfl_xor_sync(0xffffffffu,d,1);
                d+=__shfl_xor_sync(0xffffffffu,d,2);
                f[j]+=float(d)*__uint_as_float(wp[16+col]);
            }
        }
    }
    #pragma unroll
    for (int j=0;j<NG;++j)
        if (ni+j<nt && (lane&3)==0)
            y[(ni+j)*8+col]=__float2half_rn(f[j]*sa[0]);
}

template<int W,int NG,int MT>
void launch_mma(const uint2* a,const float* sa,const uint32_t* w,__half* y,int m,int n,int k,cudaStream_t st) {
    int count=((m+15)/16+MT-1)/MT*((n/8+NG-1)/NG);
    mma_g16<W,NG,MT><<<(count+W-1)/W,W*32,0,st>>>(a,sa,w,y,m,n,k);
}

template<int W,int NG>
void launch_vector(const int8_t* a,const float* sa,const uint32_t* w,__half* y,int n,int k,cudaStream_t st) {
    int count=(n/8+NG-1)/NG;
    vector_g16<W,NG><<<(count+W-1)/W,W*32,0,st>>>(a,sa,w,y,n,k);
}
}

torch::Tensor w4a8_g16_cuda(torch::Tensor a,torch::Tensor sa,torch::Tensor packed,
    int64_t warps,int64_t ntiles,int64_t mtiles,bool vector) {
    TORCH_CHECK(a.is_cuda() && a.is_contiguous() && a.dim()==2 && a.scalar_type()==at::kChar,
        "Expected contiguous CUDA INT8 A");
    for (const auto& t:{sa,packed})
        TORCH_CHECK(t.is_cuda() && t.device()==a.device() && t.is_contiguous(),"Wrong G16 device/layout");
    c10::cuda::CUDAGuard guard(a.device());
    auto prop=at::cuda::getDeviceProperties(a.get_device());
    TORCH_CHECK(prop->major==8 && prop->minor==6,"Only SM86 supported");
    int m=a.size(0),k=a.size(1);
    TORCH_CHECK(m>0 && m<=32 && k>0 && k<=4864 && k%16==0,"Wrong G16 A geometry");
    TORCH_CHECK(packed.dim()==3 && packed.scalar_type()==at::kInt &&
        packed.size(0)>0 && packed.size(0)<=32768 && packed.size(1)==k/16 && packed.size(2)==24,
        "Wrong interleaved G16 weight layout");
    TORCH_CHECK(sa.scalar_type()==at::kFloat && sa.numel()==m,"Wrong activation scales");
    TORCH_CHECK((warps==4 && (ntiles==1 || ntiles==2 || ntiles==4)) ||
        (warps==8 && (ntiles==1 || ntiles==2)),"Wrong G16 launch tile");
    TORCH_CHECK(mtiles==1 || (mtiles==2 && m>=17),"Wrong M tile reuse");
    TORCH_CHECK(!vector || (m==1 && mtiles==1),"Vector G16 requires M1");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(a.data_ptr())%4==0 && reinterpret_cast<uintptr_t>(packed.data_ptr())%4==0,
        "Unaligned G16 inputs");
    int n=packed.size(0)*8;
    auto y=torch::empty({m,n},a.options().dtype(at::kHalf));
    auto st=at::cuda::getCurrentCUDAStream(a.get_device()).stream();
    auto w=reinterpret_cast<const uint32_t*>(packed.data_ptr<int32_t>());
    auto out=reinterpret_cast<__half*>(y.data_ptr<at::Half>());
    auto s=sa.data_ptr<float>();
    if (vector) {
        if (warps==8 && ntiles==1) launch_vector<8,1>(a.data_ptr<int8_t>(),s,w,out,n,k,st);
        else if (warps==8) launch_vector<8,2>(a.data_ptr<int8_t>(),s,w,out,n,k,st);
        else if (ntiles==4) launch_vector<4,4>(a.data_ptr<int8_t>(),s,w,out,n,k,st);
        else if (ntiles==2) launch_vector<4,2>(a.data_ptr<int8_t>(),s,w,out,n,k,st);
        else launch_vector<4,1>(a.data_ptr<int8_t>(),s,w,out,n,k,st);
    } else {
        auto ap=torch::empty({(m+15)/16,k/16,32,2},a.options().dtype(at::kInt));
        auto p=reinterpret_cast<uint2*>(ap.data_ptr<int32_t>());
        int packs=((m+15)/16)*(k/16)*32;
        pack_a<<<(packs+127)/128,128,0,st>>>(a.data_ptr<int8_t>(),p,m,k);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
#define LAUNCH(MT) \
        if (warps==8 && ntiles==1) launch_mma<8,1,MT>(p,s,w,out,m,n,k,st); \
        else if (warps==8) launch_mma<8,2,MT>(p,s,w,out,m,n,k,st); \
        else if (ntiles==4) launch_mma<4,4,MT>(p,s,w,out,m,n,k,st); \
        else if (ntiles==2) launch_mma<4,2,MT>(p,s,w,out,m,n,k,st); \
        else launch_mma<4,1,MT>(p,s,w,out,m,n,k,st);
        if (mtiles==2) { LAUNCH(2) } else { LAUNCH(1) }
#undef LAUNCH
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
