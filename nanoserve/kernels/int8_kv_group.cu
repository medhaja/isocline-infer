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

// One CTA per (request, query head, context partition).
// Each partition returns FP32 max, denominator and unnormalized numerator.
__global__ void decode_partitions(const half* q, const int8_t* keys, const int8_t* values,
    const float* key_scales, const float* value_scales,
    const int64_t* slots, const bool* valid, float* partials, half* direct_out,
    int64_t capacity, int64_t width, int heads, int kv_heads, int partitions,
    int64_t q_head_stride, int64_t q_request_stride, int64_t q_dim_stride, int groups) {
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
        const int64_t base = (slot*kv_heads + kh)*D;
        const int group_size=D/groups;
        const int64_t sb=(slot*kv_heads+kh)*groups;
        const int g0=lane/group_size,g1=(lane+32)/group_size;
        const float ks0=key_scales[sb+g0],ks1=key_scales[sb+g1];
        const float vs0=value_scales[sb+g0],vs1=value_scales[sb+g1];
        float dot = q0*(static_cast<float>(keys[base+lane])*ks0) +
                    q1*(static_cast<float>(keys[base+lane+32])*ks1);
        for (int offset=16; offset>0; offset>>=1)
            dot += __shfl_down_sync(FULL, dot, offset);
        const float score = __shfl_sync(FULL, dot, 0)*0.125f;
        const float new_m = fmaxf(m, score);
        const float old_weight = l == 0.f ? 0.f : expf(m-new_m);
        const float new_weight = expf(score-new_m);
        a0 = a0*old_weight + new_weight*vs0*static_cast<float>(values[base+lane]);
        a1 = a1*old_weight + new_weight*vs1*static_cast<float>(values[base+lane+32]);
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
} // namespace

torch::Tensor int8_kv_group_decode_cuda(torch::Tensor q, torch::Tensor keys,
    torch::Tensor values, torch::Tensor key_scales, torch::Tensor value_scales,
    torch::Tensor slots, torch::Tensor valid) {
    TORCH_CHECK(q.is_cuda() && keys.is_cuda() && values.is_cuda() && key_scales.is_cuda() && value_scales.is_cuda() && slots.is_cuda() && valid.is_cuda(), "CUDA tensors required");
    TORCH_CHECK(q.device()==keys.device() && q.device()==values.device() && q.device()==slots.device() && q.device()==valid.device() && q.device()==key_scales.device() && q.device()==value_scales.device(), "device mismatch");
    TORCH_CHECK(q.scalar_type()==at::kHalf && keys.scalar_type()==at::kChar && values.scalar_type()==at::kChar && key_scales.scalar_type()==at::kFloat && value_scales.scalar_type()==at::kFloat, "FP16 Q / signed INT8 K/V / FP32 scales required");
    TORCH_CHECK(slots.scalar_type()==at::kLong && valid.scalar_type()==at::kBool, "slots int64 and valid bool required");
    TORCH_CHECK(q.dim()==4 && q.size(0)==1 && q.size(3)==D, "q must be [1,Hq,R,64]");
    TORCH_CHECK(keys.dim()==4 && keys.size(3)==D && values.sizes()==keys.sizes(), "layer KV must be [blocks,block_size,Hkv,64]");
    TORCH_CHECK(key_scales.dim()==4 && (key_scales.size(3)==2 || key_scales.size(3)==4) && value_scales.sizes()==key_scales.sizes() &&
        key_scales.size(0)==keys.size(0) && key_scales.size(1)==keys.size(1) &&
        key_scales.size(2)==keys.size(2),"KV scale shape mismatch");
    TORCH_CHECK(key_scales.is_contiguous() && value_scales.is_contiguous(),"contiguous scales required");
    TORCH_CHECK(keys.is_contiguous() && values.is_contiguous() && slots.is_contiguous() && valid.is_contiguous(), "KV and metadata must be contiguous");
    TORCH_CHECK(valid.dim()==2 && slots.dim()==1 && valid.size(0)==q.size(2) && slots.numel()==valid.numel(), "metadata shape mismatch");
    const int64_t heads=q.size(1), kv_heads=keys.size(2), requests=q.size(2), width=valid.size(1);
    TORCH_CHECK(heads>0 && kv_heads>0 && heads%kv_heads==0 && heads<=1024, "invalid GQA heads");
    TORCH_CHECK(requests<=65535 && width>0 && keys.size(0)>0 && keys.size(1)>0, "invalid capacity or width");
    c10::cuda::CUDAGuard guard(q.device());
    auto out=torch::empty({requests,heads,D},q.options());
    if (requests>0) {
        const int64_t partitions=(width-1)/TILE+1;
        TORCH_CHECK(partitions<=512, "INT8 context width exceeds 32768");
        TORCH_CHECK(requests*heads*partitions<=2147483647LL, "grid too large");
        torch::Tensor partials;
        if (partitions>1) partials=torch::empty({requests,heads,partitions,PARTIAL}, q.options().dtype(at::kFloat));
        auto stream=at::cuda::getCurrentCUDAStream(q.get_device());
        decode_partitions<<<static_cast<unsigned>(requests*heads*partitions),THREADS,0,stream.stream()>>>( 
            reinterpret_cast<const half*>(q.data_ptr<at::Half>()),
            keys.data_ptr<int8_t>(), values.data_ptr<int8_t>(),
            key_scales.data_ptr<float>(), value_scales.data_ptr<float>(),
            slots.data_ptr<int64_t>(),valid.data_ptr<bool>(),
            partitions>1 ? partials.data_ptr<float>() : nullptr,
            reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            keys.size(0)*keys.size(1),width,static_cast<int>(heads),static_cast<int>(kv_heads),static_cast<int>(partitions),
            q.stride(1),q.stride(2),q.stride(3),static_cast<int>(key_scales.size(3)));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if (partitions>1) {
        merge_partitions<<<static_cast<unsigned>(requests*heads),32,0,stream.stream()>>>(
            partials.data_ptr<float>(),reinterpret_cast<half*>(out.data_ptr<at::Half>()),static_cast<int>(partitions));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }
    return out.permute({1,0,2}).unsqueeze(0);
}

namespace {
__device__ __forceinline__ int8_t quant_i8(float x,float scale) {
    int q=__float2int_rn(x/scale);
    return static_cast<int8_t>(q<-127 ? -127 : (q>127 ? 127 : q));
}
// Four token/head vectors per CTA. Each warp handles 64 FP16 values of
// *both* K and V and scatters int8 plus their independent FP32 scales.
// Input [1,H,T,D] may be strided (RoPE/projection outputs).
__global__ void quantize_scatter(const half* k, const half* v,
    const int64_t* slots, int8_t* keys, int8_t* values, float* ks, float* vs,
    int64_t count, int64_t heads, int64_t capacity,
    int64_t khs, int64_t kts, int64_t kds,
    int64_t vhs, int64_t vts, int64_t vds, int groups) {
    const int lane=threadIdx.x&31;
    const int64_t th=int64_t(blockIdx.x)*WARPS+(threadIdx.x>>5);
    if (th>=count*heads) return;
    const int64_t t=th/heads, h=th%heads;
    const int64_t slot=slots[t];
    if (slot<0 || slot>=capacity) return;
    const int64_t kb=h*khs+t*kts, vb=h*vhs+t*vts;
    const float k0=__half2float(k[kb+lane*kds]), k1=__half2float(k[kb+(lane+32)*kds]);
    const float v0=__half2float(v[vb+lane*vds]), v1=__half2float(v[vb+(lane+32)*vds]);
    float km0=fabsf(k0),km1=fabsf(k1),vm0=fabsf(v0),vm1=fabsf(v1);
    constexpr unsigned FULL=0xffffffffu;
    const int gs=D/groups; // 16 or 32; power-of-two shuffle width.
    for (int o=gs/2;o>0;o>>=1) {
        km0=fmaxf(km0,__shfl_down_sync(FULL,km0,o,gs));
        km1=fmaxf(km1,__shfl_down_sync(FULL,km1,o,gs));
        vm0=fmaxf(vm0,__shfl_down_sync(FULL,vm0,o,gs));
        vm1=fmaxf(vm1,__shfl_down_sync(FULL,vm1,o,gs));
    }
    km0=__shfl_sync(FULL,km0,0,gs);km1=__shfl_sync(FULL,km1,0,gs);
    vm0=__shfl_sync(FULL,vm0,0,gs);vm1=__shfl_sync(FULL,vm1,0,gs);
    const float sk0=km0==0.f?1.f:km0/127.f,sk1=km1==0.f?1.f:km1/127.f;
    const float sv0=vm0==0.f?1.f:vm0/127.f,sv1=vm1==0.f?1.f:vm1/127.f;
    const int64_t j=slot*heads+h;
    if (lane%gs==0) {
        const int g=lane/gs;
        ks[j*groups+g]=sk0;ks[j*groups+g+32/gs]=sk1;
        vs[j*groups+g]=sv0;vs[j*groups+g+32/gs]=sv1;
    }
    const int64_t base=j*D;
    keys[base+lane]=quant_i8(k0,sk0);
    keys[base+lane+32]=quant_i8(k1,sk1);
    values[base+lane]=quant_i8(v0,sv0);
    values[base+lane+32]=quant_i8(v1,sv1);
}
} // namespace

void int8_kv_group_write_cuda(torch::Tensor k, torch::Tensor v, torch::Tensor slots,
    torch::Tensor keys, torch::Tensor values, torch::Tensor ks, torch::Tensor vs) {
    TORCH_CHECK(k.is_cuda() && v.is_cuda() && slots.is_cuda() && keys.is_cuda() &&
        values.is_cuda() && ks.is_cuda() && vs.is_cuda(),"CUDA tensors required");
    TORCH_CHECK(k.device()==v.device() && k.device()==slots.device() &&
        k.device()==keys.device() && k.device()==values.device() && k.device()==ks.device() &&
        k.device()==vs.device(),"device mismatch");
    TORCH_CHECK(k.scalar_type()==at::kHalf && v.scalar_type()==at::kHalf &&
        keys.scalar_type()==at::kChar && values.scalar_type()==at::kChar &&
        ks.scalar_type()==at::kFloat && vs.scalar_type()==at::kFloat &&
        slots.scalar_type()==at::kLong,"invalid KV write dtype");
    TORCH_CHECK(k.dim()==4 && k.size(0)==1 && k.size(3)==D && v.sizes()==k.sizes(),"KV input must be [1,H,T,64]");
    TORCH_CHECK(keys.dim()==4 && keys.size(3)==D && values.sizes()==keys.sizes() &&
        keys.size(0)>0 && keys.size(1)>0 && keys.size(2)>0 && k.size(1)==keys.size(2),
        "KV pool must be [blocks,block_size,H,64]");
    TORCH_CHECK(ks.dim()==4 && (ks.size(3)==2 || ks.size(3)==4) && vs.sizes()==ks.sizes() && ks.size(0)==keys.size(0) &&
        ks.size(1)==keys.size(1) && ks.size(2)==keys.size(2),"invalid scale shape");
    TORCH_CHECK(keys.is_contiguous() && values.is_contiguous() && ks.is_contiguous() &&
        vs.is_contiguous() && slots.is_contiguous() && slots.dim()==1 && slots.numel()==k.size(2),
        "invalid write metadata");
    const int64_t count=k.size(2), heads=k.size(1);
    if (count==0) return;
    TORCH_CHECK(count*heads<=2147483647LL,"write grid too large");
    c10::cuda::CUDAGuard guard(k.device());
    auto stream=at::cuda::getCurrentCUDAStream(k.get_device());
    quantize_scatter<<<static_cast<unsigned>((count*heads+WARPS-1)/WARPS),THREADS,0,stream.stream()>>>(
        reinterpret_cast<const half*>(k.data_ptr<at::Half>()),reinterpret_cast<const half*>(v.data_ptr<at::Half>()),
        slots.data_ptr<int64_t>(),keys.data_ptr<int8_t>(),values.data_ptr<int8_t>(),
        ks.data_ptr<float>(),vs.data_ptr<float>(),count,heads,keys.size(0)*keys.size(1),
        k.stride(1),k.stride(2),k.stride(3),v.stride(1),v.stride(2),v.stride(3),static_cast<int>(ks.size(3)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
// One warp per slot/head pair. Return packed-contiguous [T,H,D] then
// permute to the legacy cache.gather contract without materializing another copy.
__global__ void gather_dequant(const int8_t* keys,const int8_t* values,const float* ks,const float* vs,
    const int64_t* slots,half* outk,half* outv,int64_t n,int64_t heads,int64_t capacity,int groups) {
    int lane=threadIdx.x&31;
    int64_t th=int64_t(blockIdx.x)*WARPS+(threadIdx.x>>5);
    if(th>=n*heads)return;
    int64_t slot=slots[th/heads],h=th%heads;
    int64_t dst=th*D;
    if(slot<0 || slot>=capacity){
        outk[dst+lane]=__float2half_rn(0.f);outk[dst+lane+32]=__float2half_rn(0.f);
        outv[dst+lane]=__float2half_rn(0.f);outv[dst+lane+32]=__float2half_rn(0.f);return;
    }
    int gs=D/groups;
    int64_t j=slot*heads+h,src=j*D,sb=j*groups;
    int g0=lane/gs,g1=(lane+32)/gs;
    outk[dst+lane]=__float2half_rn(static_cast<float>(keys[src+lane])*ks[sb+g0]);
    outk[dst+lane+32]=__float2half_rn(static_cast<float>(keys[src+lane+32])*ks[sb+g1]);
    outv[dst+lane]=__float2half_rn(static_cast<float>(values[src+lane])*vs[sb+g0]);
    outv[dst+lane+32]=__float2half_rn(static_cast<float>(values[src+lane+32])*vs[sb+g1]);
}
}

std::vector<torch::Tensor> int8_kv_group_gather_cuda(torch::Tensor keys,torch::Tensor values,
    torch::Tensor ks,torch::Tensor vs,torch::Tensor slots) {
    TORCH_CHECK(keys.is_cuda() && values.is_cuda() && ks.is_cuda() && vs.is_cuda() && slots.is_cuda(),"CUDA required");
    TORCH_CHECK(keys.device()==values.device() && keys.device()==ks.device() && keys.device()==vs.device() && keys.device()==slots.device(),"device mismatch");
    TORCH_CHECK(keys.scalar_type()==at::kChar && values.scalar_type()==at::kChar && ks.scalar_type()==at::kFloat && vs.scalar_type()==at::kFloat && slots.scalar_type()==at::kLong,"invalid dtype");
    TORCH_CHECK(keys.dim()==4 && keys.size(3)==D && values.sizes()==keys.sizes() &&
        keys.size(0)>0 && keys.size(1)>0 && keys.size(2)>0,"invalid pool layout");
    TORCH_CHECK(ks.dim()==4 && (ks.size(3)==2 || ks.size(3)==4) && vs.sizes()==ks.sizes() &&
        ks.size(0)==keys.size(0) && ks.size(1)==keys.size(1) && ks.size(2)==keys.size(2),"invalid scale shape");
    TORCH_CHECK(keys.is_contiguous() && values.is_contiguous() && ks.is_contiguous() && vs.is_contiguous() &&
        slots.dim()==1 && slots.is_contiguous(),"contiguous pool and int64 slots required");
    c10::cuda::CUDAGuard guard(keys.device());
    int64_t n=slots.numel(),heads=keys.size(2);
    TORCH_CHECK(n*heads<=2147483647LL,"gather grid too large");
    auto k=torch::empty({n,heads,D},keys.options().dtype(at::kHalf));
    auto v=torch::empty_like(k);
    if(n>0){
        auto stream=at::cuda::getCurrentCUDAStream(keys.get_device());
        gather_dequant<<<static_cast<unsigned>((n*heads+WARPS-1)/WARPS),THREADS,0,stream.stream()>>>(
            keys.data_ptr<int8_t>(),values.data_ptr<int8_t>(),ks.data_ptr<float>(),vs.data_ptr<float>(),slots.data_ptr<int64_t>(),
            reinterpret_cast<half*>(k.data_ptr<at::Half>()),reinterpret_cast<half*>(v.data_ptr<at::Half>()),
            n,heads,keys.size(0)*keys.size(1),static_cast<int>(ks.size(3)));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {k.transpose(0,1).unsqueeze(0),v.transpose(0,1).unsqueeze(0)};
}
