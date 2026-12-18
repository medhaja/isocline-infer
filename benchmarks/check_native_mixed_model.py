"""Mixed precision quality smoke check; native vs identical reference buffers."""
import argparse
import gc
import json
import os
import torch
import torch.nn.functional as F
from benchmarks.check_int4_model import PROMPTS
from benchmarks.check_mixed_precision import HOLDOUT,metrics
from isocline_infer.models.native_mixed_policy import PRESETS,policy_for,projection_counts
from isocline_infer.models.native_mixed_quantization import prepare_native_mixed,activate_native_mixed


def emit(record):
    print(json.dumps(record,allow_nan=False),flush=True)


@torch.inference_mode()
def forward(model,ids):
    out=[]
    for tokens in ids:
        x=torch.tensor([tokens],device="cuda",dtype=torch.long)
        logits=model(x).float().cpu()
        if not torch.isfinite(logits).all():raise RuntimeError("Nonfinite model logits")
        out.append(logits)
    return out


def parity(ref,native):
    if len(ref)!=len(native): raise ValueError("Outputs differ in count")
    max_rel=0.;min_cos=1.;matches=0;total=0
    for r,a in zip(ref,native):
        assert r.shape==a.shape
        rel=((a-r).square().mean().sqrt()/r.square().mean().sqrt().clamp_min(1e-12)).item()
        cos=F.cosine_similarity(r,a,dim=-1).min().item()
        max_rel=max(max_rel,rel);min_cos=min(min_cos,cos)
        matches+=int((a.argmax(-1)==r.argmax(-1)).sum());total+=r.shape[0]*r.shape[1]
    if max_rel>.02 or min_cos<.999:
        raise AssertionError(f"Native mixed parity failed: max relative RMSE={max_rel}, min cosine={min_cos}")
    return dict(max_relative_rmse=max_rel,min_logit_cosine=min_cos,top1_matches=matches,positions=total)


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model-path",default=None)
    p.add_argument("--profile",default="int4_dispatch_sm86_g64.json")
    p.add_argument("--policies",nargs="+",choices=PRESETS,default=list(PRESETS))
    a=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError("CUDA required")
    if a.model_path is None:
        from isocline_infer.server.config import ServerConfig
        a.model_path=ServerConfig().model_path
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.models.tokenizer import Tokenizer
    for flag in ("ISOCLINE_INFER_NATIVE_RMSNORM","ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM",
                 "ISOCLINE_INFER_FUSED_SWIGLU","ISOCLINE_INFER_NATIVE_PAGED_ATTENTION"):
        os.environ[flag]="0"
    os.environ["ISOCLINE_INFER_INT4_GROUP_SIZE"]="64"
    os.environ["ISOCLINE_INFER_INT4_BACKEND"]="reference"
    os.environ["ISOCLINE_INFER_INT8_BACKEND"]="reference"
    tok=Tokenizer(a.model_path)
    cal=[list(tok.encode(t)) for t in PROMPTS]
    hold=[list(tok.encode(t)) for t in HOLDOUT]
    ids=cal+hold;n=len(cal)
    assert all(len(t)>1 for t in ids)
    fp=load_model(a.model_path,device="cuda",dtype=torch.float16,weight_quantization="fp16")
    fp_logits=forward(fp,ids)
    del fp;gc.collect();torch.cuda.empty_cache()
    for name in dict.fromkeys(a.policies):
        os.environ["ISOCLINE_INFER_MIXED_POLICY"]=name
        gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
        base=torch.cuda.memory_allocated()
        model=load_model(a.model_path,device="cuda",dtype=torch.float16,weight_quantization="mixed")
        before={k:(v.data_ptr(),v.dtype,v.shape) for k,v in model.state_dict().items()}
        storage=(torch.cuda.memory_allocated()-base)/2**20
        reference=forward(model,ids)
        plan=prepare_native_mixed("cuda",torch.float16,name=name,int4_backend="adaptive",
                                  int8_backend="adaptive",profile_path=a.profile)
        active=activate_native_mixed(model,plan)
        counts=projection_counts(policy_for(name),len(model.model.layers))
        assert active=={"int4":counts["int4"],"int8":counts["int8"]}
        assert before=={k:(v.data_ptr(),v.dtype,v.shape) for k,v in model.state_dict().items()}
        native=forward(model,ids)
        emit(dict(policy=name,precision=policy_for(name),counts=counts,persistent_mib=storage,
                  native_reference_parity=parity(reference,native),
                  calibration=metrics(fp_logits[:n],native[:n],cal),
                  holdout=metrics(fp_logits[n:],native[n:],hold)))
        del model,reference,native,plan
        gc.collect();torch.cuda.empty_cache()
    print("ALL NATIVE MIXED MODEL PARITY CHECKS PASSED",flush=True)


if __name__=="__main__":main()
