"""Export calibrated packed checkpoints and verify direct reference/native load."""
import argparse
import gc
import json
import os
from pathlib import Path
import time

import torch

from benchmarks.check_gptq_int4 import CALIBRATION,HOLDOUT
from benchmarks.check_native_mixed_model import forward,parity
from isocline_infer.models.int4_calibration import collect_input_moments,convert_calibrated_model,projections
from isocline_infer.models.int4_gptq import collect_group_hessians,convert_gptq_model
from isocline_infer.models.int4_quantization import quantize_model_int4
from isocline_infer.models.mixed_quantization import quantize_mixed_model
from isocline_infer.models.quantized_checkpoint import (
    MODES, WEIGHTS, checkpoint_policy, save_quantized_checkpoint,
)
from isocline_infer.models.weight_loader import load_model
from isocline_infer.models.tokenizer import Tokenizer


def emit(**obj):
    print(json.dumps(obj,allow_nan=False),flush=True)


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def same_state(a,b):
    aa,bb=a.state_dict(),b.state_dict()
    if set(aa)!=set(bb):
        raise AssertionError("Reloaded state keys differ")
    for key in aa:
        if aa[key].dtype!=bb[key].dtype or aa[key].shape!=bb[key].shape or not torch.equal(aa[key],bb[key]):
            raise AssertionError(f"Reloaded tensor differs: {key}")
    if b.config.tie_word_embeddings:
        assert b.lm_head.weight is b.model.embed_tokens.weight
    return len(aa)


def load_timed(path, backend):
    os.environ["ISOCLINE_INFER_INT4_BACKEND"]=backend
    os.environ["ISOCLINE_INFER_INT8_BACKEND"]=backend
    cleanup()
    base=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    model=load_model(path,device="cuda",dtype=torch.float16,weight_quantization="checkpoint")
    torch.cuda.synchronize()
    return model,dict(seconds=time.perf_counter()-t,
                      persistent_mib=(torch.cuda.memory_allocated()-base)/2**20,
                      load_peak_mib=(torch.cuda.max_memory_allocated()-base)/2**20)


@torch.no_grad()
def run(args):
    source=Path(args.model_path)
    root=Path(args.output_root)
    for mode in args.modes:
        if (root/mode).exists():
            raise FileExistsError(f"{root/mode} already exists; choose a different --output-root")
    tok=Tokenizer(source)
    ids=[list(tok.encode(t)) for t in HOLDOUT]
    cal=[list(tok.encode(t)) for t in CALIBRATION]
    assert all(len(s)>1 for s in ids+cal)
    h=None
    if any(m in ("activation_weighted","gptq_block") for m in args.modes):
        fp=load_model(source,device="cuda",dtype=torch.float16,weight_quantization="fp16")
        t=time.perf_counter()
        h=collect_group_hessians(fp,(torch.tensor([s],device="cuda",dtype=torch.long) for s in cal),64)
        torch.cuda.synchronize()
        emit(stage="calibration",prompts=len(cal),tokens=sum(map(len,cal)),projections=len(h),
             seconds=time.perf_counter()-t)
        del fp
        cleanup()
    for mode in args.modes:
        os.environ["ISOCLINE_INFER_INT4_BACKEND"]="reference"
        os.environ["ISOCLINE_INFER_INT8_BACKEND"]="reference"
        model=load_model(source,device="cuda",dtype=torch.float16,weight_quantization="fp16")
        t=time.perf_counter()
        meta=None
        if mode=="activation_weighted":
            moments={key:h[key].diagonal(dim1=-2,dim2=-1).flatten()[:mod.in_features]
                     .to(mod.weight.device).contiguous() for key,_,mod in projections(model)}
            convert_calibrated_model(model,moments,64)
            del moments
        elif mode=="gptq_block":
            def progress(key,report):
                if report["projections"]%28==0:
                    emit(stage="gptq_progress",layer=key[0]+1,projections=report["projections"])
            convert_gptq_model(model,h,64,.01,args.row_chunk,progress)
        elif mode=="maxabs_int4":
            quantize_model_int4(model,64)
        else:
            quantize_mixed_model(model,checkpoint_policy(mode),64)
        if mode in ("activation_weighted","gptq_block"):
            meta=dict(corpus="v8_handwritten_v1",prompts=len(cal),tokens=sum(map(len,cal)))
            if mode=="gptq_block":
                meta["damping"]=.01
        torch.cuda.synchronize()
        conversion=time.perf_counter()-t
        logits=forward(model,ids)
        folder=root/mode
        t=time.perf_counter()
        manifest=save_quantized_checkpoint(model,source,folder,mode,calibration=meta)
        save_seconds=time.perf_counter()-t
        # Direct reload from standalone directory, without original model files.
        assert not list(folder.glob("model*.safetensors"))
        restored_tok=Tokenizer(folder)
        assert restored_tok.stop_token_ids==tok.stop_token_ids
        assert restored_tok.vocab_size==tok.vocab_size
        assert [list(restored_tok.encode(s)) for s in HOLDOUT]==ids
        ref,ref_stats=load_timed(folder,"reference")
        count=same_state(model,ref)
        restored=forward(ref,ids)
        reference_parity=parity(logits,restored)
        bitwise_logits=all(torch.equal(a,b) for a,b in zip(logits,restored))
        del model,logits
        cleanup()
        native,native_stats=load_timed(folder,"adaptive")
        count_native=same_state(ref,native)
        native_logits=forward(native,ids)
        native_parity=parity(restored,native_logits)
        assert count_native==count
        emit(stage="roundtrip",mode=mode,path=str(folder),
             checkpoint_mib=manifest["weight_bytes"]/2**20,
             tensor_count=manifest["tensor_count"],projection_counts=manifest["projection_counts"],
             exact_reference_tensors=count,exact_native_tensors=count_native,
             exact_reference_logits=bitwise_logits,reference_parity=reference_parity,
             native_parity=native_parity,conversion_seconds=conversion,save_seconds=save_seconds,
             reference_direct_load=ref_stats,native_direct_load=native_stats,
             sha256=manifest["weight_sha256"],standalone_tokenizer=True)
        del ref,native,restored,native_logits
        cleanup()
    print("ALL PACKED CHECKPOINT ROUNDTRIPS PASSED",flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model-path",default=None)
    p.add_argument("--output-root",default="checkpoints/isocline_infer_v9")
    p.add_argument("--modes",nargs="+",choices=MODES,
                   default=["activation_weighted","gptq_block","quality550"])
    p.add_argument("--profile",default="int4_dispatch_sm86_g64.json")
    p.add_argument("--row-chunk",type=int,default=1024)
    a=p.parse_args()
    if len(set(a.modes))!=len(a.modes):
        p.error("Duplicate modes")
    if a.model_path is None:
        from isocline_infer.server.config import ServerConfig
        a.model_path=ServerConfig().model_path
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    for flag in ("ISOCLINE_INFER_NATIVE_RMSNORM","ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM",
                 "ISOCLINE_INFER_FUSED_SWIGLU","ISOCLINE_INFER_NATIVE_PAGED_ATTENTION"):
        os.environ[flag]="0"
    os.environ.pop("ISOCLINE_INFER_QUANTIZED_CHECKPOINT",None)
    os.environ["ISOCLINE_INFER_INT4_DISPATCH_PROFILE"]=a.profile
    os.environ["ISOCLINE_INFER_INT4_GROUP_SIZE"]="64"
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    run(a)


if __name__=="__main__":
    main()
