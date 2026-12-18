"""Optional tiled model dispatch; original kernels remain the fallback."""
import math
import torch
from isocline_infer.models.int4_native_model import ModelInt4Dispatch
from isocline_infer.kernels.int4_tiled_profile import load_overlay

class TiledModelInt4Dispatch(ModelInt4Dispatch):
    def __init__(self,profile,device,*,overlay_path,base_profile_path):
        self.routes=load_overlay(overlay_path,base_profile_path)
        super().__init__(profile,device)
        from isocline_infer.kernels import int4_tensor_tiled as tiled
        with torch.cuda.device(self.device):
            if torch.cuda.get_device_capability(self.device)!=(8,6):
                raise ValueError("Tiled profile requires measured SM86 device")
            if self.routes:
                tiled.load_extension()
        self._tiled=tiled.forward
        print(f"[Isocline Infer] INT4 tiled overlay enabled: {len(self.routes)} routes",flush=True)

    def backend(self,x,packed_weight,group_size,bias=None):
        previous=super().backend(x,packed_weight,group_size,bias)
        if (group_size!=64 or x.dtype!=torch.float16 or
            packed_weight.dtype!=torch.uint8 or packed_weight.device!=x.device or
            not x.is_contiguous() or not packed_weight.is_contiguous() or
            x.data_ptr()%16 or packed_weight.data_ptr()%4):
            return previous
        key=(x.shape[-1],packed_weight.shape[0],math.prod(x.shape[:-1]),bias is not None)
        route=self.routes.get(key)
        if route is not None and route[1]==previous:
            return "tiled_"+route[0]
        return previous

    def __call__(self,x,packed_weight,scales,group_size,bias=None):
        choice=self.backend(x,packed_weight,group_size,bias)
        if choice.startswith("tiled_"):
            return self._tiled(x,packed_weight,scales,group_size,bias,tile=choice[6:])
        # Match the V1 dispatch's existing branches exactly, without a second
        # Python lookup in each projection.
        if choice=="v1":
            return self._v1(x,packed_weight,scales,group_size,bias)
        if choice=="v2":
            return self._v2(x,packed_weight,scales,group_size,bias)
        if choice=="v3_auto":
            return self._v3(x,packed_weight,scales,group_size,bias,split_k=0)
        return self.adaptive(x,packed_weight,scales,group_size,bias)
