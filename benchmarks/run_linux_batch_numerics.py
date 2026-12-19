"""Diagnostic: fixed token histories under different prefill/decode batch shapes.

Not a throughput benchmark and not a recreation of mixed HTTP scheduling.
Reference is serial FP16 Isocline, not an independent correctness oracle.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from benchmarks.benchmark_cross_engine import digest, save
from benchmarks.run_linux_fp16_comparison import ROOT, configure_linux_threading
from benchmarks.run_sglang_comparison import baseline

LAYOUTS = {
    "serial_repeat": (1,1),
    "wide_prefill_serial_decode": (32,1),
    "serial_prefill_wide_decode": (1,32),
    "prefill_256_decode_32": (2,32),
    "prefill_2048_decode_32": (16,32),
    "prefill_4096_decode_32": (32,32),
}


def groups(count, width):
    if type(width) is not int or not 1 <= width <= 32 or count < 1:
        raise ValueError("Invalid group geometry")
    return [(i,min(i+width,count)) for i in range(0,count,width)]


def select_trial(manifest, repeat):
    cases = [c for c in manifest["cases"] if c["concurrency"] == 32 and
             c["prompt_tokens"] == 128 and c["cap"] == 32 and c["repeat"] == repeat]
    if len(cases) != 1 or len(cases[0]["requests"]) != 32:
        raise ValueError("Expected one exact 32-request C32 trial")
    return cases[0]


def quality_summary(rows, expected_count):
    keys = {(r["request_index"],r["step"]) for r in rows}
    if len(rows) != expected_count or len(keys) != expected_count:
        raise ValueError("Missing or duplicated checkpoint results")
    different = [r for r in rows if r["reference_top1"] != r["actual_top1"]]
    return dict(checkpoints=len(rows), top1_mismatches=len(different),
                exact_logit_rows=sum(r["max_abs_error"] == 0 for r in rows),
                max_abs_error=max(r["max_abs_error"] for r in rows),
                max_relative_rmse=max(r["relative_rmse"] for r in rows),
                min_cosine=min(r["cosine"] for r in rows),
                mean_top5_overlap=sum(r["top5_overlap"] for r in rows)/len(rows),
                max_reference_margin_on_mismatch=max(
                    (r["reference_margin"] for r in different),default=None),
                mismatch_rows=different,
                strict_teacher_forced_top1_match=not different)


def compare_logits(torch, actual, reference, start, step):
    # Full vocabulary, identical teacher-forced history. Compare in FP32.
    a = actual.float()
    r = reference.to(device=a.device,dtype=torch.float32)
    if a.ndim != 2 or a.shape != r.shape or not bool(torch.isfinite(a).all() & torch.isfinite(r).all()):
        raise RuntimeError("Invalid or nonfinite logits")
    diff = a-r
    max_err = diff.abs().amax(dim=1)
    rel = diff.square().mean(dim=1).sqrt()/r.square().mean(dim=1).sqrt().clamp_min(1e-12)
    cos = torch.nn.functional.cosine_similarity(a,r,dim=1)
    rt = r.topk(5,dim=1)
    at = a.topk(5,dim=1)
    overlap = (rt.indices[:,:,None] == at.indices[:,None,:]).any(dim=2).float().mean(dim=1)
    values = torch.stack((max_err,rel,cos,overlap,rt.values[:,0]-rt.values[:,1],
                         at.values[:,0]-at.values[:,1]),dim=1).cpu().tolist()
    rid, aid = r.argmax(dim=1).cpu().tolist(), a.argmax(dim=1).cpu().tolist()
    result = []
    for i,(e,rm,c,o,margin,actual_margin) in enumerate(values):
        if not all(math.isfinite(x) for x in (e,rm,c,o,margin,actual_margin)):
            raise RuntimeError("Nonfinite comparison metric")
        result.append(dict(request_index=start+i,step=step,reference_top1=rid[i],
                           actual_top1=aid[i],reference_margin=margin,actual_margin=actual_margin,
                           max_abs_error=e,relative_rmse=rm,cosine=c,top5_overlap=o))
    return result


def run_layout(torch, model, prompts, steps, prefill_width, decode_width, *,
               teacher=None, reference=None):
    from isocline_infer.engine.batch import BatchItem
    from isocline_infer.engine.batch_executor import BatchedModelExecutor
    ex = BatchedModelExecutor(model,num_blocks=1024,block_size=16)
    states = []
    count = len(prompts)
    ref_mode = teacher is None
    if ref_mode != (reference is None):
        raise ValueError("Teacher and reference logits must be supplied together")
    if ref_mode:
        # At most ~300 MiB CPU storage for 32x32x151936 FP16 logits.
        teacher = [[None]*count for _ in range(steps)]
        reference = torch.empty((steps,count,model.config.vocab_size),dtype=torch.float16,device="cpu")
    rows = []
    def observe(logits,start,end,step):
        if logits.shape != (end-start,model.config.vocab_size):
            raise RuntimeError("Unexpected model output geometry")
        if ref_mode:
            if not bool(torch.isfinite(logits).all()):
                raise RuntimeError("Nonfinite reference logits")
            reference[step,start:end].copy_(logits.detach().cpu())
            teacher[step][start:end] = logits.argmax(dim=1).cpu().tolist()
        else:
            rows.extend(compare_logits(torch,logits,reference[step,start:end],start,step))
    try:
        for i in range(count):
            states.append(ex.create_request(f"numerics-{i}"))
        for lo,hi in groups(count,prefill_width):
            logits=ex.execute_batch([BatchItem(states[i],prompts[i])
                                    for i in range(lo,hi)],greedy=False)
            observe(logits,lo,hi,0)
        for step in range(1,steps):
            for lo,hi in groups(count,decode_width):
                logits=ex.execute_batch([BatchItem(states[i],[teacher[step-1][i]])
                                        for i in range(lo,hi)],greedy=False)
                observe(logits,lo,hi,step)
        if any(s.length != len(prompts[i])+steps-1 for i,s in enumerate(states)):
            raise RuntimeError("Unexpected KV history length")
        graph=ex.decode_graphs.stats()
        if ex.packed_batch_metadata:
            graph["packed_batch_metadata"] = ex.memory_stats()["packed_batch_metadata"]
        if not graph["replays"] or graph["greedy_replays"]:
            raise RuntimeError("Expected logits graph replay, not captured argmax")
        return (teacher,reference,graph) if ref_mode else (rows,graph)
    finally:
        if not ex.failed:
            for state in states:
                if not state.closed:
                    ex.release_request(state)
            ex.clear_prefix_cache()
            ex.cache.allocator.check_invariants()
            if ex.cache.allocator.num_free != ex.cache.num_blocks:
                raise RuntimeError("KV blocks leaked")
        del ex
        gc.collect()
        torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--baseline-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--repeat",type=int,choices=(1,2),default=1)
    p.add_argument("--fused-graph-parity",action="store_true",
                   help="Compare fused graph updates against packed metadata at fixed 32/32 layout")
    p.add_argument("--packed-metadata-parity",action="store_true",
                   help="Compare packed metadata against original metadata at fixed 32/32 layout")
    p.add_argument("--packed-qkv-parity",action="store_true",
                   help="Compare split versus packed QKV at fixed 32/32 layout")
    a=p.parse_args()
    if sys.platform!="linux" or a.output_dir.exists():
        p.error("Linux and fresh output directory required")
    configure_linux_threading()
    model_path=a.model_path.resolve(strict=True)
    manifest,prior,_=baseline(a.baseline_dir,model_path)
    trial=select_trial(manifest,a.repeat)
    # Set flags before loading engine implementation and native extensions.
    from run_isocline_infer_v2 import plan,clean_environment
    env=clean_environment(os.environ,plan("small-fp16",model_path=model_path)["environment"])
    os.environ.clear()
    os.environ.update(env)
    import torch
    from importlib.metadata import version
    from isocline_infer.models.tokenizer import Tokenizer
    from isocline_infer.models.weight_loader import load_model
    from isocline_infer.kernels.preload import preload_cuda_extensions
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    runtime=dict(torch=str(torch.__version__),cuda=torch.version.cuda,
                 gpu=torch.cuda.get_device_name(0),capability=list(torch.cuda.get_device_capability(0)),
                 transformers=version("transformers"))
    if any(runtime[k]!=prior[k] for k in runtime):
        p.error("Use original baseline environment")
    tok=Tokenizer(model_path)
    prompts=[list(tok.encode_chat(q["messages"])) for q in trial["requests"]]
    if any(len(ids)!=trial["prompt_tokens"] for ids in prompts):
        raise RuntimeError("Prompt tokenizer parity failed")
    a.output_dir.mkdir(parents=True)
    if sum((a.fused_graph_parity,a.packed_metadata_parity,a.packed_qkv_parity))>1:
        p.error("Choose one exact-layout diagnostic")
    layouts = ({"packed_qkv_4096":(32,32)} if a.packed_qkv_parity else
               {"fused_graph_4096":(32,32)} if a.fused_graph_parity else
               {"packed_metadata_4096": (32,32)} if a.packed_metadata_parity else LAYOUTS)
    ref_width = 32 if a.packed_metadata_parity or a.fused_graph_parity or a.packed_qkv_parity else 1
    meta=dict(schema=1,commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
              model=str(model_path),runtime=runtime,workload_sha256=digest(manifest),
              case=trial["id"],prompt_ids_sha256=digest(prompts),layouts=layouts,
              reference_layout=[ref_width,ref_width],
              scope="offline teacher-forced logits; no throughput or HTTP parity claim",
              complete=False,results={})
    save(a.output_dir/"summary.json",meta)
    try:
        model=load_model(model_path,weight_quantization="fp16").eval()
        preload_cuda_extensions()
        with torch.inference_mode():
            os.environ["ISOCLINE_INFER_PACKED_BATCH_METADATA"]=str(int(a.fused_graph_parity or a.packed_qkv_parity))
            os.environ["ISOCLINE_INFER_FUSED_GRAPH_METADATA"]="0"
            teacher,ref,graph=run_layout(torch,model,prompts,trial["cap"],ref_width,ref_width)
            save(a.output_dir/"reference_tokens.json",dict(prompt_ids_sha256=digest(prompts),
                                                         teacher_tokens_step_major=teacher))
            meta["reference_graph"]=graph
            meta["reference_stop_token_predictions"]=sum(t in tok.stop_token_ids for step in teacher for t in step)
            if a.packed_qkv_parity:
                from isocline_infer.models.weight_loader import enable_packed_qkv
                meta["packed_qkv_layers"]=enable_packed_qkv(model)
            for name,(prefill,decode) in layouts.items():
                if a.packed_metadata_parity:
                    os.environ["ISOCLINE_INFER_PACKED_BATCH_METADATA"]="1"
                if a.fused_graph_parity:
                    os.environ["ISOCLINE_INFER_FUSED_GRAPH_METADATA"]="1"
                print(f"=== {name}: prefill={prefill} decode={decode} ===",flush=True)
                rows,graph=run_layout(torch,model,prompts,trial["cap"],prefill,decode,
                                      teacher=teacher,reference=ref)
                report=quality_summary(rows,len(prompts)*trial["cap"])
                report["graph"]=graph
                save(a.output_dir/(name+".json"),rows)
                meta["results"][name]=report
                print(json.dumps({k:v for k,v in report.items() if k not in ("graph","mismatch_rows")}),flush=True)
                save(a.output_dir/"summary.json",meta)
            meta["complete"]=True
            if a.packed_qkv_parity:
                result=meta["results"]["packed_qkv_4096"]
                meta["packed_qkv_exact"]=result["exact_logit_rows"]==len(prompts)*trial["cap"]
                # Exploratory numerical safety gate, not a general quality claim.
                meta["packed_qkv_numerical_gate"]=(meta["packed_qkv_layers"]==24
                    and result["graph"].get("packed_batch_metadata",{}).get("builds")==trial["cap"]
                    and result["max_relative_rmse"]<=0.01 and result["min_cosine"]>=0.9999
                    and result["top1_mismatches"]<=5
                    and (result["max_reference_margin_on_mismatch"] or 0)<=0.05)
                if not meta["packed_qkv_numerical_gate"]:
                    raise RuntimeError("Packed QKV fixed-history numerical gate failed")
            elif a.fused_graph_parity:
                result=meta["results"]["fused_graph_4096"]
                g=result["graph"]
                meta["fused_graph_exact"]=(result["exact_logit_rows"]==len(prompts)*trial["cap"]
                    and g["fused_metadata_updates"]==g["metadata_reuse_updates"]>0)
                if not meta["fused_graph_exact"]:
                    raise RuntimeError("Fixed-layout fused graph parity or activation failed")
            elif a.packed_metadata_parity:
                result=meta["results"]["packed_metadata_4096"]
                meta["packed_metadata_exact"]=(
                    result["exact_logit_rows"]==len(prompts)*trial["cap"] and
                    result["graph"].get("packed_batch_metadata",{}).get("builds")==trial["cap"])
                if not meta["packed_metadata_exact"]:
                    raise RuntimeError("Fixed-layout packed metadata parity or activation failed")
            else:
                meta["serial_repeat_exact"]=meta["results"]["serial_repeat"]["exact_logit_rows"]==len(prompts)*trial["cap"]
    except Exception as exc:
        meta["error"]=repr(exc)
        raise
    finally:
        save(a.output_dir/"summary.json",meta)


if __name__=="__main__":
    main()
