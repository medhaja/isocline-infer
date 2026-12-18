"""Opt-in CUDA acceleration for the validated M4B K8-G8 / affine V4-G16 layout."""
import torch
from isocline_infer.memory.mixed_kv_reference import MixedKVReferenceCache
from isocline_infer.kernels import mixed_kv_native as native

MODE = "k8g8_v4a16"

class NativeMixedKVCache(MixedKVReferenceCache):
    def __init__(self,config,num_blocks=1024,block_size=16,device="cuda",
                 dtype=torch.float16,*,decode_backend="native"):
        if decode_backend not in ("native","dense"):
            raise ValueError("Expected native or dense decode")
        self.decode_backend=decode_backend
        super().__init__(config,num_blocks,block_size,device,dtype,mode=MODE)
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Initialize native mixed KV before capture")
            native.load_extension()
        print(f"[Isocline Infer] KV cache: {MODE} {decode_backend}; persistent pool {self.memory_mib:.2f} MiB",flush=True)

    def _layer_buffers(self,layer_idx):
        self._storage._layer(layer_idx)
        return (self.keys[layer_idx],self.values[layer_idx],
                self.key_scales[layer_idx],self.value_scales[layer_idx],self.value_offsets[layer_idx])

    @torch.no_grad()
    def write(self,layer_idx,slots,key,value):
        native.write(key,value,slots,*self._layer_buffers(layer_idx))

    def gather(self,layer_idx,slots):
        return native.gather(*self._layer_buffers(layer_idx),slots)

    def native_decode(self,q,layer_idx,metadata):
        slots,valid=metadata
        if self.decode_backend=="native" and valid.ndim==2 and 1<=valid.shape[1]<=32768:
            return native.decode(q,*self._layer_buffers(layer_idx),slots,valid)
        # CUDA gather tolerates invalid sentinel slots; preserve existing
        # dense engine semantics (each real/dummy row has >=1 valid token).
        from isocline_infer.models.paged_attention import vectorized_decode_attention
        return vectorized_decode_attention(q,self,layer_idx,metadata)
