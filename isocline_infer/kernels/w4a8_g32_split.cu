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

// Weight tile: 128 bytes of packed nibbles followed by eight FP32 scales.
// 160 bytes = five aligned 32-byte sectors. Each lane loads two K16
// fragments together, accumulating both integer dot products before scaling.
// MT=2 computes both M16 row tiles using one loaded weight fragment.
template<int WARPS,int NG,int MT>
__global__ void mma_g32_split(const uint2* a,const uint32_t* w,
    float* y,int m,int n,int k,int splits) {
    int lane=threadIdx.x&31;
    int wi=blockIdx.x*WARPS+(threadIdx.x>>5);
    int nt=n/8,kt=k/16,nw=(nt+NG-1)/NG;
    int mi=(wi/nw)*MT,ni=(wi%nw)*NG;
    if (mi>=(m+15)/16) return;
    int row=mi*16+(lane>>2),col=(lane&3)*2;
    float f[MT][NG][4]={};
    #pragma unroll 1
    for (int gi=(kt/2)*blockIdx.y/splits; gi<(kt/2)*(blockIdx.y+1)/splits; ++gi) {
        uint2 av[MT],av2[MT];
        #pragma unroll
        for (int t=0;t<MT;++t) {
            av[t]=a[((mi+t)*kt+gi*2)*32+lane];
            av2[t]=a[((mi+t)*kt+gi*2+1)*32+lane];
        }
        #pragma unroll
        for (int j=0;j<NG;++j) {
            if (ni+j<nt) {
                const uint32_t* wp=w+((ni+j)*(kt/2)+gi)*40;
                uint32_t packed=wp[lane];
                uint32_t b=expand4(packed&0xffffu),b2=expand4(packed>>16);
                float s0=__uint_as_float(wp[32+col]),s1=__uint_as_float(wp[33+col]);
                #pragma unroll
                for (int t=0;t<MT;++t) {
                    int d[4]={};
                    im8(d,av[t],b);
                    im8(d,av2[t],b2);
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
                    if (r<m) y[(blockIdx.y*m+r)*n+nc+(i&1)]=f[t][j][i];
                }
            }
        }
    }
}

// Single-row specialization: each lane computes two DP4A operations,
// then four lanes reduce the 32-element dot before applying its scale.
template<int WARPS,int NG>
__global__ void vector_g32_split(const int8_t* a,const uint32_t* w,
    float* y,int n,int k,int splits) {
    int lane=threadIdx.x&31;
    int wi=blockIdx.x*WARPS+(threadIdx.x>>5);
    int nt=n/8,kt=k/16,ni=wi*NG;
    if (ni>=nt) return;
    int col=lane>>2;
    float f[NG]={};
    #pragma unroll 1
    for (int gi=(kt/2)*blockIdx.y/splits;gi<(kt/2)*(blockIdx.y+1)/splits;++gi) {
        int av=int(*reinterpret_cast<const uint32_t*>(a+gi*32+(lane&3)*4));
        int av2=int(*reinterpret_cast<const uint32_t*>(a+gi*32+16+(lane&3)*4));
        #pragma unroll
        for (int j=0;j<NG;++j) {
            if (ni+j<nt) {
                const uint32_t* wp=w+((ni+j)*(kt/2)+gi)*40;
                uint32_t packed=wp[lane];
                int b=int(expand4(packed&0xffffu)),b2=int(expand4(packed>>16));
                int d=__dp4a(av2,b2,__dp4a(av,b,0));
                d+=__shfl_xor_sync(0xffffffffu,d,1);
                d+=__shfl_xor_sync(0xffffffffu,d,2);
                f[j]+=float(d)*__uint_as_float(wp[32+col]);
            }
        }
    }
    #pragma unroll
    for (int j=0;j<NG;++j)
        if (ni+j<nt && (lane&3)==0)
            y[blockIdx.y*n+(ni+j)*8+col]=f[j];
}

// Deterministic reduction: FP32 partition sums in ascending split order,
 // activation scale applied once, FP16 conversion once. No atomics.
__global__ void reduce_split(const float* parts,const float* sa,__half* out,int m,int n,int splits) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int mn=m*n;
    if (i>=mn) return;
    float sum=0.f;
    #pragma unroll 1
    for (int s=0;s<splits;++s) sum+=parts[s*mn+i];
    out[i]=__float2half_rn(sum*sa[i/n]);
}

template<int W,int MT>
void launch_mma(const uint2* a,const uint32_t* w,float* parts,int m,int n,int k,int splits,cudaStream_t st) {
    int count=((m+15)/16+MT-1)/MT*(n/8);
    mma_g32_split<W,1,MT><<<dim3((count+W-1)/W,splits),W*32,0,st>>>(a,w,parts,m,n,k,splits);
}

template<int W>
void launch_vector(const int8_t* a,const uint32_t* w,float* parts,int n,int k,int splits,cudaStream_t st) {
    int count=n/8;
    vector_g32_split<W,1><<<dim3((count+W-1)/W,splits),W*32,0,st>>>(a,w,parts,n,k,splits);
}
}

torch::Tensor w4a8_g32_split_cuda(torch::Tensor a,torch::Tensor sa,torch::Tensor packed,
    int64_t warps,int64_t mtiles,int64_t splits,bool vector) {
    TORCH_CHECK(a.is_cuda() && a.is_contiguous() && a.dim()==2 && a.scalar_type()==at::kChar,
        "Expected contiguous CUDA INT8 A");
    for (const auto& t:{sa,packed})
        TORCH_CHECK(t.is_cuda() && t.device()==a.device() && t.is_contiguous(),"Wrong split G32 device/layout");
    c10::cuda::CUDAGuard guard(a.device());
    auto prop=at::cuda::getDeviceProperties(a.get_device());
    TORCH_CHECK(prop->major==8 && prop->minor==6,"Only SM86 supported");
    TORCH_CHECK(a.size(0)>0 && a.size(0)<=32 && a.size(1)>0 && a.size(1)<=4864 && a.size(1)%32==0,
        "Wrong split G32 A geometry");
    int m=a.size(0),k=a.size(1);
    TORCH_CHECK(packed.dim()==3 && packed.scalar_type()==at::kInt &&
        packed.size(0)>0 && packed.size(0)<=512 && packed.size(1)==k/32 && packed.size(2)==40,
        "Wrong interleaved G32 weight layout (small N only)");
    TORCH_CHECK(sa.scalar_type()==at::kFloat && sa.numel()==m,"Wrong activation scales");
    TORCH_CHECK((warps==2 || warps==4 || warps==8) &&
        (splits==2 || splits==4 || splits==8 || splits==16) && splits<=k/32,"Wrong split G32 launch tile");
    TORCH_CHECK(mtiles==1 || (mtiles==2 && m>=17),"Wrong M tile reuse");
    TORCH_CHECK(!vector || (m==1 && mtiles==1),"Vector G32 requires M1");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(a.data_ptr())%4==0 && reinterpret_cast<uintptr_t>(packed.data_ptr())%4==0,
        "Unaligned split G32 inputs");
    int n=packed.size(0)*8;
    auto y=torch::empty({m,n},a.options().dtype(at::kHalf));
    auto partial=torch::empty({splits,m,n},a.options().dtype(at::kFloat));
    auto st=at::cuda::getCurrentCUDAStream(a.get_device()).stream();
    auto w=reinterpret_cast<const uint32_t*>(packed.data_ptr<int32_t>());
    auto parts=partial.data_ptr<float>();
    if (vector) {
        if (warps==2) launch_vector<2>(a.data_ptr<int8_t>(),w,parts,n,k,splits,st);
        else if (warps==4) launch_vector<4>(a.data_ptr<int8_t>(),w,parts,n,k,splits,st);
        else launch_vector<8>(a.data_ptr<int8_t>(),w,parts,n,k,splits,st);
    } else {
        auto ap=torch::empty({(m+15)/16,k/16,32,2},a.options().dtype(at::kInt));
        auto p=reinterpret_cast<uint2*>(ap.data_ptr<int32_t>());
        int packs=((m+15)/16)*(k/16)*32;
        pack_a<<<(packs+127)/128,128,0,st>>>(a.data_ptr<int8_t>(),p,m,k);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
#define LAUNCH(MT) \
        if (warps==2) launch_mma<2,MT>(p,w,parts,m,n,k,splits,st); \
        else if (warps==4) launch_mma<4,MT>(p,w,parts,m,n,k,splits,st); \
        else launch_mma<8,MT>(p,w,parts,m,n,k,splits,st);
        if (mtiles==2) { LAUNCH(2) } else { LAUNCH(1) }
#undef LAUNCH
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    reduce_split<<<(m*n+255)/256,256,0,st>>>(parts,sa.data_ptr<float>(),
        reinterpret_cast<__half*>(y.data_ptr<at::Half>()),m,n,splits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
