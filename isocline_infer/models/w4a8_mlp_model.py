"""Experimental calibrated G32 MLP; FP16 and W8 fallbacks remain intact.

Preparation and mode changes must occur outside inference mode / live graphs.
No loader, serving default, checkpoint format, or embedding changes.
"""
from collections import Counter
import torch
from torch import nn

from isocline_infer.models.w4a8_mlp_policy import MODES,GEOMETRY,select
from isocline_infer.models.w8a8_model import signature,eligible
from isocline_infer.models.w4a8_calibration import (_scale_search,calibration_ids_hash)
from isocline_infer.kernels.w4a8_g32_native import pack_weights,linear as gate_linear
from isocline_infer.kernels.w4a8_g32_split import linear as down_linear


@torch.no_grad()
def collect(model,model_path):
    from isocline_infer.kernels.w8a8_triton import quantize_activations
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.models.w8a8_smoothing import CALIBRATION
    if model.training or getattr(model,"w8a8_mode",None)!="smooth_combined" or hasattr(model,"w4a8_mlp_mode"):
        raise ValueError("Expected unmodified smooth combined W8A8 control")
    tok=Tokenizer(model_path)
    ids=[list(tok.encode_chat([{"role":"user","content":t}])) for t in CALIBRATION]
    ids += [list(tok.encode(t)) for t in CALIBRATION]
    h=calibration_ids_hash(ids)
    if any(not row for row in ids) or h!=model.w8a8_calibration["calibration_sha256"]:
        raise ValueError("Calibration corpus mismatch")
    totals,counts,handles={},{},[]
    def record(key,x,inverse):
        a,s=quantize_activations(x.reshape(-1,x.shape[-1]).contiguous(),inverse)
        moment=(a.float()*s[:,None]).square().sum(0)
        if key in totals:
            totals[key].add_(moment)
        else:
            totals[key]=moment
        counts[key]=counts.get(key,0)+a.shape[0]
    try:
        for i,layer in enumerate(model.model.layers):
            m=layer.mlp
            handles.append(m.w8a8_gate_up.register_forward_pre_hook(
                lambda mod,args,i=i:record((i,"gate_up"),args[0],mod.w8a8_inverse)))
            handles.append(m.down_proj.register_forward_pre_hook(
                lambda mod,args,i=i:record((i,"down"),args[0],mod.w8a8_inverse)))
        for row in ids:
            model.model(torch.tensor([row],device=model.lm_head.weight.device,dtype=torch.long))
    finally:
        for handle in handles:
            handle.remove()
    tokens=sum(map(len,ids))
    expected={(i,k) for i in range(24) for k in GEOMETRY}
    if set(totals)!=expected or any(counts[k]!=tokens for k in expected):
        raise RuntimeError("Incomplete MLP activation calibration")
    return {k:v/tokens for k,v in totals.items()},dict(calibration_sha256=h,tokens=tokens,
        sequences=len(ids),projections=len(totals),method="balanced_diagonal_raw_fp16",covariance_mix=.25)


@torch.no_grad()
def quantize(raw,inverse,moment,*,row_chunk=1024):
    """Use 25% activation second moment / 75% isotropic reconstruction.

    Target smoothed original FP16 weights, not twice-quantized W8 weights.
    Scale search minimizes the diagonal surrogate independently per group.
    """
    if (raw.ndim!=2 or raw.dtype!=torch.float16 or raw.shape[1]%32
            or inverse.shape!=moment.shape or inverse.shape!=(raw.shape[1],)
            or not 1<=row_chunk<=4096 or raw.device!=inverse.device or raw.device!=moment.device
            or not torch.isfinite(moment).all().item() or (moment<0).any().item()
            or not torch.isfinite(inverse).all().item() or (inverse<=0).any().item()):
        raise ValueError("Invalid MLP quantization geometry")
    n,k=raw.shape
    imp=(.75*moment.mean()+.25*moment).clamp_min(1e-8).reshape(k//32,32)
    imp=imp/imp.mean()
    packed=torch.empty((n,k//2),dtype=torch.uint8,device=raw.device)
    scales=torch.empty((k//32,n),dtype=torch.float32,device=raw.device)
    loss=torch.zeros(2,device=raw.device,dtype=torch.float64)
    for lo in range(0,n,row_chunk):
        hi=min(n,lo+row_chunk)
        w=(raw[lo:hi].float()*inverse.reciprocal()).reshape(-1,k//32,32)
        q,s=_scale_search(w,imp)
        loss[0]+=((w-q*s.unsqueeze(-1)).square()*imp).sum()
        loss[1]+=(w.square()*imp).sum()
        q=q.reshape(-1,k).to(torch.int16)
        packed[lo:hi]=((q[:,::2]&15)|((q[:,1::2]&15)<<4)).to(torch.uint8)
        scales[:,lo:hi]=s.T
    if not torch.isfinite(loss).all().item() or not (torch.isfinite(scales)&(scales>0)).all().item():
        raise RuntimeError("Invalid quantization")
    return packed,scales,float(loss[0]/loss[1].clamp_min(1e-20))


class MLPDispatch(nn.Module):
    def __init__(self,index,mlp,gate,down):
        super().__init__()
        self.index=index
        self.mode="off"
        self.selected_width=None
        self.calls=Counter()
        self.register_buffer("gate",gate,persistent=False)
        self.register_buffer("down",down,persistent=False)
        self.sigs=self.signatures(mlp)
        if any(s is None for s in self.sigs):
            raise ValueError("Need version-tracked frozen parameters and scales")
        self.eval()

    @staticmethod
    def signatures(m):
        return tuple(signature(w) for w in (m.gate_proj.weight,m.up_proj.weight,m.down_proj.weight,
                        m.w8a8_gate_up.w8a8_inverse,m.down_proj.w8a8_inverse))

    def forward(self,x,m):
        from isocline_infer.kernels.w8a8_triton import packed_swiglu
        from isocline_infer.models.swiglu_activation import swiglu_activation
        if (self.mode=="off" or self.training or m.training or torch.is_grad_enabled()
                or not x.is_cuda or x.dtype!=torch.float16 or not x.is_contiguous()
                or x.ndim<1 or x.shape[-1]!=896 or self.signatures(m)!=self.sigs
                or not all(eligible(x,w,s) for w,s in zip(
                    (m.gate_proj.weight,m.up_proj.weight,m.down_proj.weight),self.sigs))
                or x.device!=self.gate.device or x.device!=self.down.device
                or self.gate.dtype!=torch.int32 or self.down.dtype!=torch.int32
                or torch.cuda.get_device_capability(x.device)!=(8,6)):
            return None
        width=x.numel()//896
        if self.selected_width is not None and width!=self.selected_width:
            return None
        gate=select("gate_up",width,self.mode,896,9728)
        down=select("down",width,self.mode,4864,896)
        if gate is None and down is None:
            return None
        if gate is not None:
            combined=packed_swiglu(gate_linear(x,self.gate,variant=gate,
                inverse_scale=m.w8a8_gate_up.w8a8_inverse))
            self.calls[f"gate_up:{width}"]+=1
        else:
            combined=m.w8a8_gate_up(x,m.gate_proj,m.up_proj)
            if combined is None:
                combined=swiglu_activation(m.gate_proj(x),m.up_proj(x))
        if down is not None:
            out=down_linear(combined.contiguous(),self.down,variant=down,
                inverse_scale=m.down_proj.w8a8_inverse)
            self.calls[f"down:{width}"]+=1
            return out
        return m.down_proj(combined)


@torch.no_grad()
def prepare(model,moments):
    if torch.is_inference_mode_enabled() or model.training or getattr(model,"w8a8_mode",None)!="smooth_combined" or hasattr(model,"w4a8_mlp_mode"):
        raise ValueError("Prepare once on version-tracked frozen smooth W8A8 model")
    cfg=model.config
    w=model.lm_head.weight
    if (cfg.hidden_size,cfg.intermediate_size,cfg.num_hidden_layers,cfg.vocab_size)!=(896,4864,24,151936) or not w.is_cuda or w.dtype!=torch.float16 or torch.cuda.get_device_capability(w.device)!=(8,6):
        raise ValueError("Only measured SM86 model supported")
    if set(moments)!={(i,k) for i in range(24) for k in GEOMETRY}:
        raise ValueError("Missing activation calibration")
    caches,report=[],{}
    for i,layer in enumerate(model.model.layers):
        m=layer.mlp
        if m.w8a8_gate_up.fused or hasattr(m,"w4a8_mlp"):
            raise ValueError("Expected unfused control")
        g,gs,ge=quantize(torch.cat((m.gate_proj.weight,m.up_proj.weight)),m.w8a8_gate_up.w8a8_inverse,moments[i,"gate_up"])
        d,ds,de=quantize(m.down_proj.weight,m.down_proj.w8a8_inverse,moments[i,"down"])
        caches.append(MLPDispatch(i,m,pack_weights(g,gs),pack_weights(d,ds)))
        report[str(i)]={"gate_up":ge,"down":de}
    from isocline_infer.kernels.w4a8_g32_native import load_extension as load_gate
    from isocline_infer.kernels.w4a8_g32_split import load_extension as load_down
    load_gate()
    load_down()
    for layer,cache in zip(model.model.layers,caches):
        layer.mlp.w4a8_mlp=cache
    model.w4a8_mlp_mode="off"
    return report,sum(t.numel()*t.element_size() for c in caches for t in (c.gate,c.down))


def activate(model,mode):
    if mode not in MODES or not hasattr(model,"w4a8_mlp_mode"):
        raise ValueError("Unprepared model or invalid mode")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Cannot switch during graph capture")
    for layer in model.model.layers:
        c=layer.mlp.w4a8_mlp
        c.mode=mode
        c.selected_width=None
        c.calls.clear()
    model.w4a8_mlp_mode=mode


def stats(model):
    return {"mode":model.w4a8_mlp_mode,"layers":{
        str(i):dict(layer.mlp.w4a8_mlp.calls) for i,layer in enumerate(model.model.layers)}}
