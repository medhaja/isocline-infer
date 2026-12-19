#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int THREADS = 256;

// Only called for a scheduler-validated pure decode batch. Input layout:
// [ids n | positions n | writes n | last n | reads R | offsets n | lengths n].
// All destinations are distinct, graph-owned static buffers.
__global__ void update_metadata(const int64_t* flat, const int64_t* scratch,
    int64_t* input, int64_t* positions, int64_t* writes, int64_t* last,
    int64_t* slots, bool* valid, int n, int size, int width, int reads) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size * width) return;
    int row = i / width;
    int col = i % width;
    if (row < n) {
        int64_t off = flat[4*n + reads + row];
        int64_t len = flat[5*n + reads + row];
        // Malformed internal metadata must fail rather than read outside flat.
        if (off < 0 || off >= reads || len <= 0 || len > width || len > reads-off) {
            asm volatile("trap;");
            return;
        }
        bool keep = col < len;
        slots[i] = flat[4*n + off + (keep ? col : 0)];
        valid[i] = keep;
    } else {
        slots[i] = scratch[row-n];
        valid[i] = col == 0;
    }
    if (i < size) {
        bool real = i < n;
        input[i] = real ? flat[i] : 0;
        positions[i] = real ? flat[n+i] : 0;
        writes[i] = real ? flat[2*n+i] : scratch[i-n];
        last[i] = n == size ? flat[3*n+i] : i;
    }
}
}

void fused_graph_metadata_cuda(torch::Tensor flat, torch::Tensor scratch,
    torch::Tensor input, torch::Tensor positions, torch::Tensor writes,
    torch::Tensor last, torch::Tensor slots, torch::Tensor valid, int64_t n) {
    TORCH_CHECK(flat.is_cuda() && flat.scalar_type() == at::kLong &&
        flat.dim() == 1 && flat.is_contiguous(), "flat metadata must be contiguous CUDA int64");
    TORCH_CHECK(valid.is_cuda() && valid.device()==flat.device() &&
        valid.scalar_type()==at::kBool && valid.dim()==2 && valid.is_contiguous(),
        "valid mask must be contiguous CUDA bool matrix");
    for (auto t : {scratch,input,positions,writes,last,slots}) {
        TORCH_CHECK(t.is_cuda() && t.device()==flat.device() &&
            t.scalar_type()==at::kLong && t.is_contiguous(),
            "metadata buffers must be contiguous CUDA int64 on same device");
    }
    int64_t size=valid.size(0), width=valid.size(1);
    TORCH_CHECK(n>=1 && n<=size && size<=32 && width>=1 && width<=2048,
        "unsupported fused metadata geometry");
    int64_t reads=flat.numel()-6*n;
    TORCH_CHECK(reads>=n && reads<=n*width && scratch.numel()>=size-n,
        "invalid packed metadata or scratch capacity");
    TORCH_CHECK(input.dim()==2 && input.size(0)==1 && input.size(1)==size &&
        positions.dim()==1 && positions.numel()==size &&
        writes.dim()==1 && writes.numel()==size && last.dim()==1 && last.numel()==size &&
        slots.dim()==1 && slots.numel()==size*width, "destination geometry mismatch");
    c10::cuda::CUDAGuard guard(flat.device());
    auto stream=at::cuda::getCurrentCUDAStream(flat.get_device());
    update_metadata<<<static_cast<unsigned>((size*width+THREADS-1)/THREADS),
        THREADS,0,stream.stream()>>>(flat.data_ptr<int64_t>(),scratch.data_ptr<int64_t>(),
        input.data_ptr<int64_t>(),positions.data_ptr<int64_t>(),writes.data_ptr<int64_t>(),
        last.data_ptr<int64_t>(),slots.data_ptr<int64_t>(),valid.data_ptr<bool>(),
        static_cast<int>(n),static_cast<int>(size),static_cast<int>(width),static_cast<int>(reads));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
