#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <cmath>

namespace {
constexpr int D=128, WARPS=4, THREADS=32*WARPS, TILE=64, PARTIAL=D+2;
constexpr unsigned FULL=0xffffffffu;

// Direct pooled KV reads; one CTA per request/head/partition.
// Each warp owns interleaved tokens and each lane four head dimensions.
// FP32 dot, online softmax, numerator, denominator and partition merge.
__global__ void partitions128(const half* q,const half* k,const half* v,
    const int64_t* slots,const bool* valid,float* parts,
    int64_t capacity,int width,int heads,int kv_heads,int partitions,
    int64_t hs,int64_t rs,int64_t ds) {
    int p=blockIdx.x%partitions, rh=blockIdx.x/partitions;
    int r=rh/heads,h=rh%heads,kh=h/(heads/kv_heads);
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    int begin=p*TILE,end=begin+TILE<width?begin+TILE:width;
    int64_t qb=int64_t(h)*hs+int64_t(r)*rs;
    float query[4],acc[4]={0.f,0.f,0.f,0.f};
    #pragma unroll
    for(int j=0;j<4;++j)query[j]=__half2float(q[qb+(lane+j*32)*ds]);
    float m=-CUDART_INF_F,l=0.f;
    bool bad=false;
    for(int t=begin+warp;t<end;t+=WARPS) {
        int64_t i=int64_t(r)*width+t;
        if(!valid[i])continue;
        int64_t slot=slots[i];
        // A bad *valid* index cannot be dereferenced; signal nonfinite
        // output instead of silently treating it as padding.
        if(slot<0 || slot>=capacity){bad=true;continue;}
        int64_t base=(slot*kv_heads+kh)*D;
        float dot=0.f;
        #pragma unroll
        for(int j=0;j<4;++j)dot+=query[j]*__half2float(k[base+lane+j*32]);
        for(int step=16;step>0;step>>=1)dot+=__shfl_down_sync(FULL,dot,step);
        float score=__shfl_sync(FULL,dot,0)*0.08838834764831845f;
        if(!isfinite(score)){bad=true;continue;}
        float vals[4];bool lane_bad=false;
        #pragma unroll
        for(int j=0;j<4;++j){
            vals[j]=__half2float(v[base+lane+j*32]);
            lane_bad|=!isfinite(vals[j]);
        }
        if(__any_sync(FULL,lane_bad)){bad=true;continue;}
        float next=fmaxf(m,score);
        float old=l==0.f?0.f:expf(m-next),nw=expf(score-next);
        #pragma unroll
        for(int j=0;j<4;++j)acc[j]=acc[j]*old+nw*vals[j];
        l=l*old+nw;m=next;
    }
    __shared__ float maxima[WARPS],sums[WARPS],nums[WARPS][D];
    if(lane==0){maxima[warp]=m;sums[warp]=bad?CUDART_NAN_F:l;}
    #pragma unroll
    for(int j=0;j<4;++j)nums[warp][lane+j*32]=acc[j];
    __syncthreads();
    if(warp==0){
        float gm=-CUDART_INF_F,den=0.f,out[4]={0.f,0.f,0.f,0.f};
        bool invalid=false;
        #pragma unroll
        for(int w=0;w<WARPS;++w){
            invalid|=!isfinite(sums[w]);
            if(sums[w]>0.f)gm=fmaxf(gm,maxima[w]);
        }
        #pragma unroll
        for(int w=0;w<WARPS;++w)if(sums[w]>0.f){
            float weight=expf(maxima[w]-gm);
            den+=weight*sums[w];
            #pragma unroll
            for(int j=0;j<4;++j)out[j]+=weight*nums[w][lane+j*32];
        }
        int64_t base=int64_t(blockIdx.x)*PARTIAL;
        if(lane==0){parts[base]=gm;parts[base+1]=invalid?CUDART_NAN_F:den;}
        #pragma unroll
        for(int j=0;j<4;++j)parts[base+2+lane+j*32]=out[j];
    }
}

// A warp merges all nonempty partitions; no CPU read, no full KV gather.
__global__ void merge128(const float* parts,half* output,int partitions) {
    int rh=blockIdx.x,lane=threadIdx.x;
    const float* root=parts+int64_t(rh)*partitions*PARTIAL;
    bool bad=false;float gm=-CUDART_INF_F,den=0.f,acc[4]={0.f,0.f,0.f,0.f};
    for(int p=0;p<partitions;++p){
        const float* tile=root+int64_t(p)*PARTIAL;
        bad|=!isfinite(tile[1]);
        if(tile[1]>0.f)gm=fmaxf(gm,tile[0]);
    }
    for(int p=0;p<partitions;++p){
        const float* tile=root+int64_t(p)*PARTIAL;
        if(tile[1]>0.f){
            float scale=expf(tile[0]-gm);
            den+=scale*tile[1];
            #pragma unroll
            for(int j=0;j<4;++j)acc[j]+=scale*tile[2+lane+j*32];
        }
    }
    #pragma unroll
    for(int j=0;j<4;++j)
        output[int64_t(rh)*D+lane+j*32]=__float2half_rn(!bad&&den>0.f?acc[j]/den:CUDART_NAN_F);
}
} // namespace

torch::Tensor native_paged_attention_d128_cuda(torch::Tensor q,torch::Tensor keys,
    torch::Tensor values,torch::Tensor slots,torch::Tensor valid){
    TORCH_CHECK(q.is_cuda()&&keys.is_cuda()&&values.is_cuda()&&slots.is_cuda()&&valid.is_cuda(),"CUDA tensors required");
    TORCH_CHECK(q.device()==keys.device()&&q.device()==values.device()&&q.device()==slots.device()&&q.device()==valid.device(),"device mismatch");
    TORCH_CHECK(q.scalar_type()==at::kHalf&&keys.scalar_type()==at::kHalf&&values.scalar_type()==at::kHalf,"FP16 Q/K/V required");
    TORCH_CHECK(slots.scalar_type()==at::kLong&&valid.scalar_type()==at::kBool,"slots int64 and valid bool required");
    TORCH_CHECK(q.dim()==4&&q.size(0)==1&&q.size(3)==D,"q must be [1,Hq,R,128]");
    TORCH_CHECK(keys.dim()==4&&keys.size(3)==D&&values.sizes()==keys.sizes(),"KV must be [blocks,block_size,Hkv,128]");
    TORCH_CHECK(keys.is_contiguous()&&values.is_contiguous()&&slots.is_contiguous()&&valid.is_contiguous(),"KV and metadata must be contiguous");
    TORCH_CHECK(valid.dim()==2&&slots.dim()==1&&valid.size(0)==q.size(2)&&slots.numel()==valid.numel(),"metadata shape mismatch");
    const int64_t heads=q.size(1),kv_heads=keys.size(2),rows=q.size(2),width=valid.size(1);
    TORCH_CHECK(heads>0&&heads<=128&&kv_heads>0&&heads%kv_heads==0,"invalid GQA heads");
    TORCH_CHECK(rows>0&&rows<=32&&width>0&&width<=2048&&keys.size(0)>0&&keys.size(1)>0,"invalid D128 capacity, rows or width");
    c10::cuda::CUDAGuard guard(q.device());
    const int partitions=(int(width)+TILE-1)/TILE;
    auto out=torch::empty({rows,heads,D},q.options());
    auto parts=torch::empty({rows,heads,partitions,PARTIAL},q.options().dtype(at::kFloat));
    auto stream=at::cuda::getCurrentCUDAStream(q.get_device());
    partitions128<<<static_cast<unsigned>(rows*heads*partitions),THREADS,0,stream.stream()>>>(
        reinterpret_cast<const half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(keys.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(values.data_ptr<at::Half>()),
        slots.data_ptr<int64_t>(),valid.data_ptr<bool>(),parts.data_ptr<float>(),
        keys.size(0)*keys.size(1),int(width),int(heads),int(kv_heads),partitions,q.stride(1),q.stride(2),q.stride(3));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    merge128<<<static_cast<unsigned>(rows*heads),32,0,stream.stream()>>>(
        parts.data_ptr<float>(),reinterpret_cast<half*>(out.data_ptr<at::Half>()),partitions);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out.permute({1,0,2}).unsqueeze(0);
}
