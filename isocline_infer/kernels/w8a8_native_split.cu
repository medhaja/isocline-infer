#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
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

__device__ __forceinline__ __half scaled(int d,float sa,float sw) {
    // Match Triton's acc.to(float32)*sa*sw (no reassociation).
    return __float2half_rn(__fmul_rn(__fmul_rn(__int2float_rn(d),sa),sw));
}

// A already quantized into fragments by the fused Triton producer.
// [ceil(M/16),K/16,32] uint2, B [N/8,K/16,32] uint32.
// M tiles reuse the same loaded B fragment. Each partition accumulates in
// INT32, exactly; K<=4864 bounds all partial and total sums below 2^31.
template<int WARPS,int MT>
__global__ void mma_split(const uint2* a,const uint32_t* w,const float* sa,const float* sw,
    int* parts,__half* y,int m,int n,int k,int splits) {
    int lane=threadIdx.x&31;
    int wi=blockIdx.x*WARPS+(threadIdx.x>>5);
    int nt=n/8,kt=k/16,mi=(wi/nt)*MT,ni=wi%nt;
    if (mi>=(m+15)/16) return;
    int row=mi*16+(lane>>2),col=ni*8+(lane&3)*2;
    int d[MT][4]={};
    #pragma unroll 1
    for (int gi=kt*blockIdx.y/splits;gi<kt*(blockIdx.y+1)/splits;++gi) {
        uint32_t b=w[(ni*kt+gi)*32+lane];
        #pragma unroll
        for (int t=0;t<MT;++t)
            im8(d[t],a[((mi+t)*kt+gi)*32+lane],b);
    }
    #pragma unroll
    for (int t=0;t<MT;++t) {
        #pragma unroll
        for (int j=0;j<4;++j) {
            int r=row+t*16+(j>>1)*8,c=col+(j&1);
            if(r<m) {
                int pos=r*n+c;
                if(splits==1) y[pos]=scaled(d[t][j],sa[r],sw[c]);
                else parts[blockIdx.y*m*n+pos]=d[t][j];
            }
        }
    }
}

// A single row uses DP4A without M16 padding. Four lanes collaborate per
// output row; the integer warp reduction happens once after the whole split.
template<int WARPS>
__global__ void vector_split(const int8_t* a,const uint32_t* w,const float* sa,const float* sw,
    int* parts,__half* y,int n,int k,int splits) {
    int lane=threadIdx.x&31;
    int wi=blockIdx.x*WARPS+(threadIdx.x>>5);
    if(wi>=n/8) return;
    int kt=k/16,acc=0;
    #pragma unroll 1
    for(int gi=kt*blockIdx.y/splits;gi<kt*(blockIdx.y+1)/splits;++gi) {
        int av=int(*reinterpret_cast<const uint32_t*>(a+gi*16+(lane&3)*4));
        int b=int(w[(wi*kt+gi)*32+lane]);
        acc=__dp4a(av,b,acc);
    }
    acc+=__shfl_xor_sync(0xffffffffu,acc,1);
    acc+=__shfl_xor_sync(0xffffffffu,acc,2);
    if((lane&3)==0) {
        int c=wi*8+(lane>>2);
        if(splits==1) y[c]=scaled(acc,sa[0],sw[c]);
        else parts[blockIdx.y*n+c]=acc;
    }
}

__global__ void reduce_split(const int* parts,const float* sa,const float* sw,
    __half* out,int m,int n,int splits) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int mn=m*n;
    if(i>=mn) return;
    int sum=0;
    #pragma unroll 1
    for(int s=0;s<splits;++s) sum+=parts[s*mn+i];
    out[i]=scaled(sum,sa[i/n],sw[i%n]);
}

template<int W,int MT>
void launch_mma(const uint2* a,const uint32_t* w,const float* sa,const float* sw,
    int* parts,__half* y,int m,int n,int k,int splits,cudaStream_t st) {
    int count=((m+15)/16+MT-1)/MT*(n/8);
    mma_split<W,MT><<<dim3((count+W-1)/W,splits),W*32,0,st>>>(a,w,sa,sw,parts,y,m,n,k,splits);
}

template<int W>
void launch_vector(const int8_t* a,const uint32_t* w,const float* sa,const float* sw,
    int* parts,__half* y,int n,int k,int splits,cudaStream_t st) {
    int count=n/8;
    vector_split<W><<<dim3((count+W-1)/W,splits),W*32,0,st>>>(a,w,sa,sw,parts,y,n,k,splits);
}
}

torch::Tensor w8a8_native_split_cuda(torch::Tensor a,torch::Tensor sa,torch::Tensor w,torch::Tensor sw,
    int64_t m64,int64_t k64,int64_t warps,int64_t mtiles,int64_t splits,bool vector) {
    TORCH_CHECK(a.is_cuda() && a.is_contiguous(),"Expected contiguous CUDA A");
    for(const auto& t:{sa,w,sw})
        TORCH_CHECK(t.is_cuda() && t.device()==a.device() && t.is_contiguous(),"Device/layout mismatch");
    c10::cuda::CUDAGuard guard(a.device());
    auto prop=at::cuda::getDeviceProperties(a.get_device());
    TORCH_CHECK(prop->major==8 && prop->minor==6,"Only SM86 supported");
    TORCH_CHECK(m64>0 && m64<=32 && k64>0 && k64<=4864 && k64%16==0,"Invalid M/K");
    int m=m64,k=k64;
    TORCH_CHECK(w.scalar_type()==at::kInt && w.dim()==3 && w.size(0)>0 && w.size(0)<=1216
        && w.size(1)==k/16 && w.size(2)==32,"Invalid packed W8 layout");
    int n=w.size(0)*8;
    TORCH_CHECK(sa.scalar_type()==at::kFloat && sa.dim()==1 && sa.numel()==m &&
        sw.scalar_type()==at::kFloat && sw.dim()==1 && sw.numel()==n,"Invalid row scales");
    TORCH_CHECK((warps==2 || warps==4 || warps==8) && (splits==1 || splits==2 || splits==4 ||
        splits==8 || splits==16) && splits<=k/16,"Invalid launch geometry");
    TORCH_CHECK(mtiles==1 || (mtiles==2 && m>=17),"Invalid M reuse");
    if(vector) {
        TORCH_CHECK(m==1 && mtiles==1 && a.scalar_type()==at::kChar && a.dim()==2 &&
            a.size(0)==m && a.size(1)==k,"Invalid DP4A A");
    } else {
        TORCH_CHECK(a.scalar_type()==at::kInt && a.dim()==4 && a.size(0)==(m+15)/16
            && a.size(1)==k/16 && a.size(2)==32 && a.size(3)==2,"Invalid packed MMA A");
    }
    TORCH_CHECK(reinterpret_cast<uintptr_t>(a.data_ptr())%(vector?4:8)==0 &&
        reinterpret_cast<uintptr_t>(w.data_ptr())%4==0,"Unaligned fragments");
    auto out=torch::empty({m,n},a.options().dtype(at::kHalf));
    torch::Tensor partial;
    int* parts=nullptr;
    if(splits>1) {
        partial=torch::empty({splits,m,n},a.options().dtype(at::kInt));
        parts=partial.data_ptr<int>();
    }
    auto st=at::cuda::getCurrentCUDAStream(a.get_device()).stream();
    auto wp=reinterpret_cast<const uint32_t*>(w.data_ptr<int32_t>());
    auto yp=reinterpret_cast<__half*>(out.data_ptr<at::Half>());
    auto sap=sa.data_ptr<float>(),swp=sw.data_ptr<float>();
    if(vector) {
        if(warps==2) launch_vector<2>(a.data_ptr<int8_t>(),wp,sap,swp,parts,yp,n,k,splits,st);
        else if(warps==4) launch_vector<4>(a.data_ptr<int8_t>(),wp,sap,swp,parts,yp,n,k,splits,st);
        else launch_vector<8>(a.data_ptr<int8_t>(),wp,sap,swp,parts,yp,n,k,splits,st);
    } else {
        auto ap=reinterpret_cast<const uint2*>(a.data_ptr<int32_t>());
#define LAUNCH(MT) \
        if(warps==2) launch_mma<2,MT>(ap,wp,sap,swp,parts,yp,m,n,k,splits,st); \
        else if(warps==4) launch_mma<4,MT>(ap,wp,sap,swp,parts,yp,m,n,k,splits,st); \
        else launch_mma<8,MT>(ap,wp,sap,swp,parts,yp,m,n,k,splits,st);
        if(mtiles==2) { LAUNCH(2) } else { LAUNCH(1) }
#undef LAUNCH
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if(splits>1) {
        reduce_split<<<(m*n+255)/256,256,0,st>>>(parts,sap,swp,yp,m,n,splits);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}
