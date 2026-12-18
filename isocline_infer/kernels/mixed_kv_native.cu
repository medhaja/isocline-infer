#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <cmath>
#include <vector>

namespace {
constexpr int D = 64;
constexpr int WARPS = 4;
constexpr int THREADS = 32 * WARPS;
constexpr int TILE = 64;
constexpr int PARTIAL = D + 2;

// Match the M4B FP16 gather representation before FP32 attention.
__device__ __forceinline__ float half_round(float x) {
    return __half2float(__float2half_rn(fminf(65504.f,fmaxf(-65504.f,x))));
}
__device__ __forceinline__ float read_key(const int8_t* k,const half* ks,int64_t j,int d) {
    return half_round(static_cast<float>(k[j*64+d])*__half2float(ks[j*8+d/8]));
}
__device__ __forceinline__ float read_value(const uint8_t* v,const half* vs,const half* vm,int64_t j,int d) {
    unsigned byte=v[j*32+d/2];
    unsigned q=(byte>>(4*(d&1)))&15;
    return half_round(static_cast<float>(q)*__half2float(vs[j*4+d/16])+__half2float(vm[j*4+d/16]));
}

// One CTA per (request, query head, context partition).
// Each partition returns FP32 max, denominator and unnormalized numerator.
__global__ void decode_partitions(const half* q, const int8_t* keys, const uint8_t* values,
    const half* key_scales, const half* value_scales, const half* value_offsets,
    const int64_t* slots, const bool* valid, float* partials, half* direct_out,
    int64_t capacity, int64_t width, int heads, int kv_heads, int partitions,
    int64_t q_head_stride, int64_t q_request_stride, int64_t q_dim_stride) {
    const int partition = blockIdx.x % partitions;
    const int rh = blockIdx.x / partitions;
    const int r = rh / heads;
    const int h = rh % heads;
    const int64_t begin = int64_t(partition) * TILE;
    const int64_t end = (begin + TILE < width) ? begin + TILE : width;
    const int kh = h / (heads / kv_heads);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr unsigned FULL = 0xffffffffu;
    const int64_t qb = int64_t(h)*q_head_stride + int64_t(r)*q_request_stride;
    const float q0 = __half2float(q[qb + lane*q_dim_stride]);
    const float q1 = __half2float(q[qb + (lane+32)*q_dim_stride]);
    float m = -CUDART_INF_F, l = 0.f, a0 = 0.f, a1 = 0.f;
    for (int64_t t = begin + warp; t < end; t += WARPS) {
        const int64_t i = int64_t(r)*width + t;
        // Uniform branches within each warp. Masked slots are never dereferenced.
        if (!valid[i]) continue;
        const int64_t slot = slots[i];
        if (slot < 0 || slot >= capacity) continue; // memory safety; caller must supply valid indices
        const int64_t j = slot*kv_heads + kh;
        const float k0 = read_key(keys,key_scales,j,lane);
        const float k1 = read_key(keys,key_scales,j,lane+32);
        const float v0 = read_value(values,value_scales,value_offsets,j,lane);
        const float v1 = read_value(values,value_scales,value_offsets,j,lane+32);
        float dot = q0*k0 + q1*k1;
        for (int offset=16; offset>0; offset>>=1)
            dot += __shfl_down_sync(FULL, dot, offset);
        const float score = __shfl_sync(FULL, dot, 0)*0.125f;
        const float new_m = fmaxf(m, score);
        const float old_weight = l == 0.f ? 0.f : expf(m-new_m);
        const float new_weight = expf(score-new_m);
        a0 = a0*old_weight + new_weight*v0;
        a1 = a1*old_weight + new_weight*v1;
        l = l*old_weight + new_weight;
        m = new_m;
    }
    __shared__ float maxima[WARPS], sums[WARPS], acc[WARPS][D];
    if (lane == 0) { maxima[warp] = m; sums[warp] = l; }
    acc[warp][lane] = a0;
    acc[warp][lane+32] = a1;
    __syncthreads();
    if (warp == 0) {
        float global_m = -CUDART_INF_F;
        #pragma unroll
        for (int w=0; w<WARPS; ++w) if (sums[w]>0.f) global_m = fmaxf(global_m,maxima[w]);
        float den = 0.f, o0 = 0.f, o1 = 0.f;
        #pragma unroll
        for (int w=0; w<WARPS; ++w) {
            if (sums[w]>0.f) {
                const float scale = expf(maxima[w]-global_m);
                den += scale*sums[w];
                o0 += scale*acc[w][lane];
                o1 += scale*acc[w][lane+32];
            }
        }
        if (partitions == 1) {
            const int64_t base = int64_t(rh)*D;
            direct_out[base+lane] = __float2half_rn(den>0.f ? o0/den : 0.f);
            direct_out[base+lane+32] = __float2half_rn(den>0.f ? o1/den : 0.f);
            return;
        }
        const int64_t base = int64_t(blockIdx.x)*PARTIAL;
        if (lane == 0) { partials[base] = global_m; partials[base+1] = den; }
        partials[base+2+lane] = o0;
        partials[base+2+lane+32] = o1;
    }
}
// Merge the unnormalized numerators using the global maximum.
// Each warp writes 64 output elements; no host-side synchronization.
__global__ void merge_partitions(const float* partials, half* out, int partitions) {
    const int rh = blockIdx.x;
    const int lane = threadIdx.x;
    const float* p = partials + int64_t(rh)*partitions*PARTIAL;
    float global_m = -CUDART_INF_F;
    for (int i=0; i<partitions; ++i) {
        const float* tile = p + int64_t(i)*PARTIAL;
        if (tile[1] > 0.f) global_m = fmaxf(global_m,tile[0]);
    }
    float den=0.f, a0=0.f, a1=0.f;
    for (int i=0; i<partitions; ++i) {
        const float* tile = p + int64_t(i)*PARTIAL;
        if (tile[1] > 0.f) {
            const float scale=expf(tile[0]-global_m);
            den += scale*tile[1];
            a0 += scale*tile[2+lane];
            a1 += scale*tile[2+lane+32];
        }
    }
    const int64_t base=int64_t(rh)*D;
    out[base+lane]=__float2half_rn(den>0.f ? a0/den : 0.f);
    out[base+lane+32]=__float2half_rn(den>0.f ? a1/den : 0.f);
}

__device__ __forceinline__ float stored_scale(float x) {
    // M4B uses actual FP16 scales, positive even for subnormal inputs.
    return __half2float(__float2half_rn(fmaxf(x,5.9604644775390625e-8f)));
}
__device__ __forceinline__ int quant(float residual,float scale,int lo,int hi) {
    int q=__float2int_rn(residual/scale);
    return q<lo?lo:(q>hi?hi:q);
}
__global__ void scatter(const half* k,const half* v,const int64_t* slots,
        int8_t* keys,uint8_t* values,half* ks,half* vs,half* vm,
        int64_t n,int64_t heads,int64_t capacity,
        int64_t khs,int64_t kts,int64_t kds,int64_t vhs,int64_t vts,int64_t vds) {
    int lane=threadIdx.x&31;
    int64_t th=int64_t(blockIdx.x)*WARPS+(threadIdx.x>>5);
    if(th>=n*heads)return;
    int64_t t=th/heads,h=th%heads,slot=slots[t];
    if(slot<0||slot>=capacity)return;
    int64_t kb=h*khs+t*kts,vb=h*vhs+t*vts,j=slot*heads+h;
    float k0=__half2float(k[kb+lane*kds]),k1=__half2float(k[kb+(lane+32)*kds]);
    float v0=__half2float(v[vb+lane*vds]),v1=__half2float(v[vb+(lane+32)*vds]);
    float km0=fabsf(k0),km1=fabsf(k1),lo0=v0,lo1=v1,hi0=v0,hi1=v1;
    constexpr unsigned F=0xffffffffu;
    for(int o=4;o>0;o>>=1){
        km0=fmaxf(km0,__shfl_xor_sync(F,km0,o,8));
        km1=fmaxf(km1,__shfl_xor_sync(F,km1,o,8));
    }
    for(int o=8;o>0;o>>=1){
        lo0=fminf(lo0,__shfl_xor_sync(F,lo0,o,16));
        lo1=fminf(lo1,__shfl_xor_sync(F,lo1,o,16));
        hi0=fmaxf(hi0,__shfl_xor_sync(F,hi0,o,16));
        hi1=fmaxf(hi1,__shfl_xor_sync(F,hi1,o,16));
    }
    float sk0=stored_scale(km0==0.f?1.f:km0/127.f);
    float sk1=stored_scale(km1==0.f?1.f:km1/127.f);
    float sv0=stored_scale(hi0==lo0?1.f:(hi0-lo0)/15.f);
    float sv1=stored_scale(hi1==lo1?1.f:(hi1-lo1)/15.f);
    if(lane%8==0){
        ks[j*8+lane/8]=__float2half_rn(sk0);
        ks[j*8+lane/8+4]=__float2half_rn(sk1);
    }
    if(lane%16==0){
        vs[j*4+lane/16]=__float2half_rn(sv0);
        vs[j*4+lane/16+2]=__float2half_rn(sv1);
        vm[j*4+lane/16]=__float2half_rn(lo0);
        vm[j*4+lane/16+2]=__float2half_rn(lo1);
    }
    keys[j*64+lane]=static_cast<int8_t>(quant(k0,sk0,-127,127));
    keys[j*64+lane+32]=static_cast<int8_t>(quant(k1,sk1,-127,127));
    int a=quant(v0-lo0,sv0,0,15),b=quant(v1-lo1,sv1,0,15);
    int a_neighbor=__shfl_xor_sync(F,a,1),b_neighbor=__shfl_xor_sync(F,b,1);
    if((lane&1)==0){
        values[j*32+lane/2]=static_cast<uint8_t>(a|(a_neighbor<<4));
        values[j*32+lane/2+16]=static_cast<uint8_t>(b|(b_neighbor<<4));
    }
}
__global__ void gather_kernel(const int8_t* keys,const uint8_t* values,
        const half* ks,const half* vs,const half* vm,const int64_t* slots,
        half* k,half* v,int64_t n,int64_t heads,int64_t capacity){
    int lane=threadIdx.x&31;
    int64_t th=int64_t(blockIdx.x)*WARPS+(threadIdx.x>>5);
    if(th>=n*heads)return;
    int64_t slot=slots[th/heads],h=th%heads,j=slot*heads+h;
    bool ok=slot>=0&&slot<capacity;
    int64_t dst=th*64;
    k[dst+lane]=__float2half_rn(ok?read_key(keys,ks,j,lane):0.f);
    k[dst+lane+32]=__float2half_rn(ok?read_key(keys,ks,j,lane+32):0.f);
    v[dst+lane]=__float2half_rn(ok?read_value(values,vs,vm,j,lane):0.f);
    v[dst+lane+32]=__float2half_rn(ok?read_value(values,vs,vm,j,lane+32):0.f);
}
const half* hp(const torch::Tensor& x){return reinterpret_cast<const half*>(x.data_ptr<at::Half>());}
half* hpw(torch::Tensor& x){return reinterpret_cast<half*>(x.data_ptr<at::Half>());}
void same_device(const torch::Tensor& x,const torch::Tensor& k){
    TORCH_CHECK(x.is_cuda() && x.device()==k.device(),"CUDA device mismatch");
}
void pool_check(const torch::Tensor& k,const torch::Tensor& v,const torch::Tensor& ks,
                const torch::Tensor& vs,const torch::Tensor& vm,const torch::Tensor& slots){
    TORCH_CHECK(k.is_cuda(),"CUDA pool required");
    same_device(v,k);same_device(ks,k);same_device(vs,k);same_device(vm,k);same_device(slots,k);
    TORCH_CHECK(k.scalar_type()==at::kChar&&v.scalar_type()==at::kByte&&
        ks.scalar_type()==at::kHalf&&vs.scalar_type()==at::kHalf&&vm.scalar_type()==at::kHalf&&
        slots.scalar_type()==at::kLong,"Expected int8 K, uint8 V, FP16 scales/min and int64 slots");
    TORCH_CHECK(k.dim()==4&&k.size(0)>0&&k.size(1)>0&&k.size(2)>0&&k.size(3)==64,"Bad K shape");
    TORCH_CHECK(v.dim()==4&&ks.dim()==4&&vs.dim()==4&&vm.dim()==4,"Bad V/scale rank");
    for(int i=0;i<3;i++){
        TORCH_CHECK(v.size(i)==k.size(i)&&ks.size(i)==k.size(i)&&vs.size(i)==k.size(i)&&vm.size(i)==k.size(i),"Pool shape mismatch");
    }
    TORCH_CHECK(v.size(3)==32&&ks.size(3)==8&&vs.size(3)==4&&vm.size(3)==4,"Bad V/scale width");
    TORCH_CHECK(k.is_contiguous()&&v.is_contiguous()&&ks.is_contiguous()&&vs.is_contiguous()&&vm.is_contiguous()&&
        slots.dim()==1&&slots.is_contiguous(),"Contiguous pool and 1D slots required");
}
} // namespace

void mixed_kv_write_cuda(torch::Tensor k,torch::Tensor v,torch::Tensor slots,
    torch::Tensor keys,torch::Tensor values,torch::Tensor ks,torch::Tensor vs,torch::Tensor vm){
    pool_check(keys,values,ks,vs,vm,slots);same_device(k,keys);same_device(v,keys);
    TORCH_CHECK(k.scalar_type()==at::kHalf&&v.scalar_type()==at::kHalf&&
        k.dim()==4&&k.size(0)==1&&k.size(1)==keys.size(2)&&k.size(3)==64&&k.sizes()==v.sizes()&&
        slots.numel()==k.size(2),"Expected FP16 [1,H,T,64] write tensors");
    int64_t n=k.size(2),h=k.size(1);
    if(!n)return;
    TORCH_CHECK(n*h<=2147483647LL,"Grid too large");
    c10::cuda::CUDAGuard guard(keys.device());
    auto stream=at::cuda::getCurrentCUDAStream(keys.get_device());
    scatter<<<static_cast<unsigned>((n*h+WARPS-1)/WARPS),THREADS,0,stream.stream()>>>(
        hp(k),hp(v),slots.data_ptr<int64_t>(),keys.data_ptr<int8_t>(),values.data_ptr<uint8_t>(),
        hpw(ks),hpw(vs),hpw(vm),n,h,keys.size(0)*keys.size(1),
        k.stride(1),k.stride(2),k.stride(3),v.stride(1),v.stride(2),v.stride(3));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> mixed_kv_gather_cuda(torch::Tensor keys,torch::Tensor values,
    torch::Tensor ks,torch::Tensor vs,torch::Tensor vm,torch::Tensor slots){
    pool_check(keys,values,ks,vs,vm,slots);
    int64_t n=slots.numel(),h=keys.size(2);
    TORCH_CHECK(n*h<=2147483647LL,"Grid too large");
    c10::cuda::CUDAGuard guard(keys.device());
    auto k=torch::empty({n,h,64},keys.options().dtype(at::kHalf));
    auto v=torch::empty_like(k);
    if(n){
        auto stream=at::cuda::getCurrentCUDAStream(keys.get_device());
        gather_kernel<<<static_cast<unsigned>((n*h+WARPS-1)/WARPS),THREADS,0,stream.stream()>>>(
            keys.data_ptr<int8_t>(),values.data_ptr<uint8_t>(),hp(ks),hp(vs),hp(vm),
            slots.data_ptr<int64_t>(),hpw(k),hpw(v),n,h,keys.size(0)*keys.size(1));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {k.transpose(0,1).unsqueeze(0),v.transpose(0,1).unsqueeze(0)};
}

torch::Tensor mixed_kv_decode_cuda(torch::Tensor q,torch::Tensor keys,torch::Tensor values,
    torch::Tensor ks,torch::Tensor vs,torch::Tensor vm,torch::Tensor slots,torch::Tensor valid){
    pool_check(keys,values,ks,vs,vm,slots);same_device(q,keys);same_device(valid,keys);
    TORCH_CHECK(q.scalar_type()==at::kHalf&&q.dim()==4&&q.size(0)==1&&q.size(3)==64,"Expected FP16 Q [1,H,R,64]");
    TORCH_CHECK(valid.scalar_type()==at::kBool&&valid.dim()==2&&valid.is_contiguous()&&
        valid.size(0)==q.size(2)&&valid.numel()==slots.numel(),"Invalid mask");
    int64_t h=q.size(1),kh=keys.size(2),r=q.size(2),width=valid.size(1);
    TORCH_CHECK(h>0&&h<=1024&&h%kh==0&&r<=65535&&width>0&&width<=32768,"Invalid GQA/context");
    int64_t parts=(width+TILE-1)/TILE;
    TORCH_CHECK(r*h*parts<=2147483647LL,"Grid too large");
    c10::cuda::CUDAGuard guard(q.device());
    auto out=torch::empty({r,h,D},q.options());
    if(r){
        torch::Tensor partials;
        if(parts>1)partials=torch::empty({r,h,parts,PARTIAL},q.options().dtype(at::kFloat));
        auto stream=at::cuda::getCurrentCUDAStream(q.get_device());
        decode_partitions<<<static_cast<unsigned>(r*h*parts),THREADS,0,stream.stream()>>>(
            hp(q),keys.data_ptr<int8_t>(),values.data_ptr<uint8_t>(),hp(ks),hp(vs),hp(vm),
            slots.data_ptr<int64_t>(),valid.data_ptr<bool>(),parts>1?partials.data_ptr<float>():nullptr,hpw(out),
            keys.size(0)*keys.size(1),width,static_cast<int>(h),static_cast<int>(kh),static_cast<int>(parts),
            q.stride(1),q.stride(2),q.stride(3));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if(parts>1){
            merge_partitions<<<static_cast<unsigned>(r*h),32,0,stream.stream()>>>(
                partials.data_ptr<float>(),hpw(out),static_cast<int>(parts));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }
    return out.permute({1,0,2}).unsqueeze(0);
}
