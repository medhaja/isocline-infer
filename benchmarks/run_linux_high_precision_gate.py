"""Full-model high-precision fused gate/up ablation on direct CUDA graphs.

Compare original FP16 reference, fused FP16 and two-sided compensated
INT8 gate/up, with FP16 down on every arm. C128 is the local compensated
winner; C256 is exploratory because reference brackets were unstable.
Do not alter production dispatch or relax the existing diagnostic gate.
"""
from benchmarks.run_linux_high_batch_w8a8 import main,arm

PROFILES=("reference","fp16_fused","compensated")
# Single fixed predeclared tile per width (selected from earlier probes).
COMP_TILES={128:(32,64,64,4,3),256:(64,64,64,4,3)}
FP16_TILES={128:(32,64,32,4,3),256:(64,64,32,4,3)}


def tile_for(profile,rows):
    if profile=="fp16_fused" and rows in FP16_TILES:
        return FP16_TILES[rows]
    if profile=="compensated" and rows in COMP_TILES:
        return COMP_TILES[rows]
    raise ValueError("Unsupported high precision projection")


def check_counts(counts,profile,captures,layers=24):
    if profile not in PROFILES or captures not in (1,2):
        raise ValueError("Invalid capture proof")
    return counts==[[3*captures if profile!="reference" else 0,0] for _ in range(layers)]


class PreparedGate:
    """Alias original FP16 packed weights and retain a two-digit cache.

    Construct outside inference mode so original Parameter versions remain
    tracked. No dispatch or temporary weight changes during graph capture.
    """
    def __init__(self,torch,mlp,scale):
        from isocline_infer.kernels.w8a8_compensated import compensated,weight_digits
        from isocline_infer.kernels.fused_fp16_mlp import fused_gate_up
        self.torch=torch
        self.mlp=mlp
        self.packed=mlp._packed_gate_up_weight
        if self.packed is None or not mlp._packed_gate_up_aliases_valid():
            raise ValueError("Prepare valid storage-aliasing packed FP16 weights")
        self.digits=weight_digits(self.packed,scale)
        self.inverse=scale.reciprocal().contiguous()
        self.weights=tuple(m.weight for m in (mlp.gate_proj,mlp.up_proj,mlp.down_proj))
        self.versions=tuple(w._version for w in self.weights)
        self.packed_version=self.packed._version
        self.compensated=compensated
        self.fused=fused_gate_up

    @property
    def bytes(self):
        return sum(t.numel()*t.element_size() for t in self.digits+(self.inverse,))

    def valid(self):
        current=tuple(m.weight for m in (self.mlp.gate_proj,self.mlp.up_proj,self.mlp.down_proj))
        return (self.packed is self.mlp._packed_gate_up_weight
                and self.packed_version==self.packed._version and self.mlp._packed_gate_up_aliases_valid()
                and all(w is old and w._version==v and not w.requires_grad
                        for w,old,v in zip(current,self.weights,self.versions)))

    def run(self,x,profile,rows,counter):
        tile=tile_for(profile,rows)
        if (self.mlp.training or self.torch.is_grad_enabled() or not self.valid()
                or not x.is_cuda or x.dtype!=self.torch.float16 or x.device!=self.packed.device
                or not x.is_contiguous() or x.shape!=(1,rows,896)):
            raise RuntimeError("Experimental high precision gate input ineligible")
        if profile=="compensated":
            y=self.compensated(x,self.digits,gate=True,mode="both",tile=tile,inverse_scale=self.inverse)
        elif profile=="fp16_fused":
            y=self.fused(x,self.packed,tile=tile)
        else:
            raise ValueError("Unknown gate profile")
        counter[0]+=1
        return self.mlp.down_proj(y)


def prepare(torch,model,scales):
    from isocline_infer.models.packed_mlp import prepare_packed_gate_up
    if prepare_packed_gate_up(model)!=24:
        raise RuntimeError("Expected 24 storage-aliasing layers")
    with torch.no_grad():
        return [PreparedGate(torch,l.mlp,scales[f"{i}.gate_up"])
                for i,l in enumerate(model.model.layers)]


def run(*args,**kwargs):
    return arm(*args,**kwargs,profiles=PROFILES,count_validator=check_counts)


if __name__=="__main__":
    main(scope=__doc__,profiles=PROFILES,prepare=prepare,arm_runner=run,
         report_name="high_precision_gate.json")
