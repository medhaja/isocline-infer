import torch
from torch import nn

from isocline_infer.models.swiglu_activation import swiglu_activation


def silu(x):
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):

    def __init__(
        self,
        hidden_size=896,
        intermediate_size=4864
    ):
        super().__init__()

        self.gate_proj = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=False
        )

        self.up_proj = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=False
        )

        self.down_proj = nn.Linear(
            intermediate_size,
            hidden_size,
            bias=False
        )

        # Benchmark-only frozen FP16 storage. Default inference is unchanged.
        self.register_buffer("_packed_gate_up_weight", None, persistent=False)
        self._packed_gate_up_extension = None
        self._packed_gate_up_enabled = False
        self._packed_gate_up_calls = 0

    def pack_gate_up(self, extension):
        modules = (self.gate_proj,self.up_proj)
        if (self.training or self._packed_gate_up_weight is not None
                or any(type(m) is not nn.Linear or m.bias is not None for m in modules)):
            raise ValueError("Expected unprepared ordinary frozen gate/up linears")
        weights=[m.weight for m in modules]
        if any(w.shape!=(4864,896) or w.requires_grad or not w.is_cuda
               or w.dtype!=torch.float16 or w.device!=weights[0].device
               or not w.is_contiguous() for w in weights):
            raise ValueError("Expected materialized frozen FP16 gate/up weights")
        with torch.inference_mode(False), torch.no_grad():
            packed=torch.cat(weights,dim=0)
            for module,weight in zip(modules,packed.split(4864)):
                module.weight=nn.Parameter(weight,requires_grad=False)
            self._packed_gate_up_weight=packed
        self._packed_gate_up_extension=extension

    def _packed_gate_up_aliases_valid(self):
        packed=self._packed_gate_up_weight
        if packed is None or packed.shape!=(9728,896) or not packed.is_contiguous():
            return False
        for i,module in enumerate((self.gate_proj,self.up_proj)):
            if type(module) is not nn.Linear or module.bias is not None:
                return False
            w=module.weight
            if (w.shape!=(4864,896) or w.requires_grad or not w.is_contiguous()
                    or w.dtype!=packed.dtype or w.device!=packed.device
                    or w.data_ptr()!=packed.data_ptr()+i*4864*896*packed.element_size()):
                return False
        return True

    def _use_packed_gate_up(self,x):
        if not self._packed_gate_up_enabled:
            return False
        from isocline_infer.models.packed_mlp import supported_rows
        packed=self._packed_gate_up_weight
        return (packed is not None and self._packed_gate_up_extension is not None
                and not self.training and not torch.is_grad_enabled()
                and x.is_cuda and x.dtype==torch.float16 and x.device==packed.device
                and x.ndim in (2,3) and x.shape[-1]==896 and x.is_contiguous()
                and supported_rows(x.numel()//896)
                and self._packed_gate_up_aliases_valid())

    def packed_gate_activation(self,x):
        if not self._use_packed_gate_up(x):
            raise ValueError("Packed gate/up dispatch ineligible")
        self._packed_gate_up_calls+=1
        y=torch.nn.functional.linear(x.reshape(-1,896),self._packed_gate_up_weight)
        z=self._packed_gate_up_extension.forward(y)
        return z.reshape(*x.shape[:-1],4864)

    def forward(self, x):

        native = getattr(self, "w4a8_mlp", None)
        if native is not None:
            result = native(x, self)
            if result is not None:
                return result

        packed = getattr(self, "w8a8_gate_up", None)
        if packed is not None:
            combined = packed(x, self.gate_proj, self.up_proj)
            if combined is not None:
                return self.down_proj(combined)

        if self._use_packed_gate_up(x):
            return self.down_proj(self.packed_gate_activation(x))

        gate = self.gate_proj(x)

        up = self.up_proj(x)

        combined = swiglu_activation(gate, up)

        return self.down_proj(combined)
