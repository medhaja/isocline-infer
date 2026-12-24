"""Opt-in, loopback-only Isocline Infer V2 serving profiles (Windows RTX 3060 6 GB)."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

from isocline_infer.checkpoint_format import (
    read_checkpoint_metadata, resolve_checkpoint_path, is_project_env,
)

# Size, weight mode, KV type, attention policy, graph context, running cap.
PROFILES = {
    "small-fp16": ("0.5b", "fp16", "fp16", "legacy", 512, 32),
    "small-int8": ("0.5b", "int8", "fp16", "legacy", 512, 32),
    "small-int4": ("0.5b", "int4", "fp16", "legacy", 512, 32),
    "small-fast": ("0.5b", "fp16", "fp16", "legacy", 512, 256),
    "small-mixed-kv": ("0.5b", "int4", "k8g8_v4a16", "legacy", 512, 32),
    "small-gptq": ("0.5b", "checkpoint", "fp16", "legacy", 512, 32),
    # Conservative serial admission: M9 1.5B long C4 token drift.
    "medium-int4": ("1.5b", "int4_stream", "fp16", "fp32", 512, 1),
    "large-int4": ("3b", "int4_stream", "fp16", "legacy", 2048, 4),
}
# "small-fast" on top of "small-fp16": the settings measured on Linux by
# benchmarks/run_linux_high_concurrency_http.py with --engine-process
# --int8-gate-up --overlap --attention-loop 64x4. Up to 256 requests at
# once and 512 tokens each; longer requests would leave the tested fast path.
FAST_ENVIRONMENT = {"ISOCLINE_INFER_"+k: v for k,v in dict(
    INT8_GATE_UP="1", FP16_ACCUMULATION="all", OVERLAP="1", STREAM_FLUSH_MS="50.0", STEP_TRACE="",
    PADDED_GRAPH="0", HIGH_CONCURRENCY_GRAPH="1", MAX_CONTEXT_PADDING_RATIO="2.0", MAX_DECODE_GRAPHS="36",
    SHARED_GRAPH_MEMORY="1", WARMUP="1", BLOCK_TABLE_ANY_LENGTHS="1", BLOCK_GQA_LOOP="64x4",
    PACKED_BATCH_METADATA="1", COMPACT_DECODE_METADATA="1", CHUNKED_DECODE="1", CHUNKED_DECODE_ALIGNMENT="1",
    BLOCK_TABLE_GQA="1", BLOCK_TABLE_GQA_GRAPH="1", EXPERIMENTAL_RAGGED_BLOCK_GRAPH="1",
    EXPERIMENTAL_DYNAMIC_BLOCK_GRAPH="1", EXPERIMENTAL_DYNAMIC_EAGER_FALLBACK="1",
    EXPERIMENTAL_GRAPH_COVERAGE="complete", EXPERIMENTAL_MIXED_BLOCK_GQA="1", EXPERIMENTAL_MIXED_PREFILL="1",
    EXPERIMENTAL_EXTENDED_PREFILL="1", EXPERIMENTAL_PREFILL_ROPE="fused", EXPERIMENTAL_DECODE_ISOLATION="0",
    EXPERIMENTAL_EXACT_FALLBACK_GRAPHS="0", EXPERIMENTAL_DECODE_ROPE="off", FUSED_GRAPH_METADATA="0",
    PACKED_QKV="0", COLD_PREFILL_GRAPH="0", BATCH_PREFILL="off", EXPERIMENTAL_DECODE="off", W8A8_MODE="off",
    W8A8_GRAPH_PLAN="", IDLE_COALESCE_MS="0").items()}
FAST_CONFIG = dict(num_blocks=8448, max_batched_tokens=2048, max_pending_requests=512, max_stream_buffer=512,
                   max_prompt_tokens=448, max_output_tokens=448, max_total_tokens=512, enable_prefix_cache=False)
GEOMETRY = {"0.5b": (24, 896, 14, 2, 64),
            "1.5b": (28, 1536, 12, 2, 128),
            "3b": (36, 2048, 16, 2, 128)}


def validate_geometry(config, size):
    hidden, heads = config["hidden_size"], config["num_attention_heads"]
    if heads <= 0 or hidden % heads:
        raise ValueError("Invalid model head geometry")
    actual = (config["num_hidden_layers"], hidden, heads,
              config["num_key_value_heads"], hidden // heads)
    if actual != GEOMETRY[size] or config.get("model_type") != "qwen2":
        raise ValueError(f"Expected Qwen2.5 {size} geometry {GEOMETRY[size]}; got {actual}")
    if size == "0.5b" and config["intermediate_size"] != 4864:
        raise ValueError("Unexpected 0.5B intermediate size")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def plan(profile, model_path=None, dispatch="int4_dispatch_sm86_g64.json",
         checkpoint="checkpoints/isocline_infer_v9/gptq_block", port=8000):
    size, weight, kv, precision, context, concurrency = PROFILES[profile]
    small = size == "0.5b"
    model = Path(model_path or ("models/qwen-" + size)).resolve()
    if not 1 <= port <= 65535:
        raise ValueError("Port must be 1..65535")
    validate_geometry(read_json(model / "config.json"), size)
    env = dict(
        ISOCLINE_INFER_WEIGHT_QUANTIZATION=weight,
        ISOCLINE_INFER_INT4_GROUP_SIZE="64",
        ISOCLINE_INFER_INT4_BACKEND="adaptive" if weight in ("int4","int4_stream","checkpoint") else "reference",
        ISOCLINE_INFER_INT8_BACKEND="adaptive" if weight in ("int8","checkpoint") else "reference",
        ISOCLINE_INFER_KV_CACHE_DTYPE=kv,
        ISOCLINE_INFER_MIXED_KV_DECODE="native" if kv != "fp16" else "reference",
        ISOCLINE_INFER_INT8_KV_DECODE="native",
        ISOCLINE_INFER_ATTENTION_PRECISION=precision,
        ISOCLINE_INFER_PREFILL_ATTENTION="reference",
        ISOCLINE_INFER_BATCHED_GRAPH="1", ISOCLINE_INFER_PADDED_GRAPH="1",
        ISOCLINE_INFER_GRAPH_GREEDY="1", ISOCLINE_INFER_REUSE_GRAPH_METADATA="1",
        ISOCLINE_INFER_VECTORIZED_DECODE="1",
        ISOCLINE_INFER_MAX_CONTEXT_PADDING_RATIO="3" if small else "2.0",
        ISOCLINE_INFER_MAX_DECODE_GRAPHS="12" if small else ("16" if size=="1.5b" else "8"),
        ISOCLINE_INFER_GRAPH_MAX_CONTEXT=str(context), ISOCLINE_INFER_LONG_GRAPH_MAX_BATCH="4",
        ISOCLINE_INFER_NATIVE_PAGED_ATTENTION="0", ISOCLINE_INFER_NATIVE_PAGED_ATTENTION_D128="0",
        ISOCLINE_INFER_NATIVE_RMSNORM=str(int(small)),
        ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM=str(int(small)),
        ISOCLINE_INFER_FUSED_SWIGLU=str(int(small)),
        ISOCLINE_INFER_GRAPH_PROFILE="0", ISOCLINE_INFER_PROFILE="0", ISOCLINE_INFER_DEBUG="0",
    )
    if weight in ("int4","int4_stream","checkpoint"):
        dispatch = Path(dispatch).resolve()
        d = read_json(dispatch)
        if (d.get("schema"),d.get("group_size"),d.get("sm_count"),d.get("gpu")) != (
                1,64,30,"NVIDIA GeForce RTX 3060 Laptop GPU") or not d.get("entries"):
            raise ValueError("Expected validated RTX 3060 Laptop G64 adaptive dispatch profile")
        env["ISOCLINE_INFER_INT4_DISPATCH_PROFILE"] = str(dispatch)
    if weight == "int4_stream":
        env["ISOCLINE_INFER_INT4_LOAD_ROWS"]="512"
    if weight == "checkpoint":
        checkpoint = resolve_checkpoint_path(checkpoint).resolve()
        try:
            manifest, _ = read_checkpoint_metadata(checkpoint)
        except FileNotFoundError as exc:
            raise ValueError(str(exc)) from exc
        if (manifest.get("format"),manifest.get("mode"),manifest.get("group_size")) != (
                "isocline-infer-packed-v1","gptq_block",64):
            raise ValueError("Expected V9 Isocline Infer GPTQ-style G64 packed checkpoint")
        env["ISOCLINE_INFER_QUANTIZED_CHECKPOINT"] = str(checkpoint)
    # Four 1,400-prompt + 64-output rows fit the 6,144 token large pool.
    # The 1.5B profile admits one running request, not all concurrent long prompts.
    config = dict(model_path=str(model),model_name="qwen2.5-"+size,host="127.0.0.1",port=port,
                  num_blocks=1024 if small else 384,block_size=16,max_running_requests=concurrency,
                  max_batched_tokens=256,prefill_chunk_size=128,max_pending_requests=64,
                  max_stream_buffer=64,max_prompt_tokens=4096 if small else (2048 if size=="1.5b" else 1400),
                  max_output_tokens=1024 if small else 64,request_timeout_seconds=180.,
                  enable_prefix_cache=small)
    fast = profile == "small-fast"
    if fast:
        env.update(FAST_ENVIRONMENT)
        config.update(FAST_CONFIG)
    return dict(profile=profile,model_size=size,config=config,environment=env,engine_process=fast)


def clean_environment(base, overrides):
    return {**{k:v for k,v in base.items() if not is_project_env(k)
               and k.upper()!="CUDA_LAUNCH_BLOCKING"}, **overrides}


def configure(p):
    e = clean_environment(os.environ,p["environment"])
    os.environ.clear()
    os.environ.update(e)


def profile_worker(p):
    """Validate the GPU and return the worker class for this profile."""
    import torch
    from isocline_infer.server.worker import InferenceWorker
    from isocline_infer.models.int4_native_model import NativeInt4Linear
    from isocline_infer.models.quantization import Int8Linear
    from isocline_infer.memory.paged_cache import PagedKVCache
    from isocline_infer.memory.mixed_kv_native_cache import NativeMixedKVCache

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    if (torch.cuda.get_device_name(0)!="NVIDIA GeForce RTX 3060 Laptop GPU"
        or torch.cuda.get_device_capability(0)!=(8,6)):
        raise RuntimeError("These release profiles are validated only on RTX 3060 Laptop GPU")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    size, weight, kv, *_ = PROFILES[p["profile"]]

    class ProfileWorker(InferenceWorker):
        def _initialize(self):
            super()._initialize()
            modules=list(self.model.modules())
            expected=7*GEOMETRY[size][0]
            n4=sum(isinstance(m,NativeInt4Linear) for m in modules)
            i8=[m for m in modules if isinstance(m,Int8Linear)]
            if weight in ("int4","int4_stream","checkpoint") and n4!=expected:
                raise RuntimeError(f"Expected {expected} native INT4 projections, found {n4}")
            if weight=="int8" and (len(i8)!=expected or any(m.int8_backend!="adaptive" for m in i8)):
                raise RuntimeError("Adaptive INT8 projections not activated")
            if weight=="fp16" and (n4 or i8):
                raise RuntimeError("Unexpected quantized modules in FP16")
            cache=self.executor.cache
            if kv=="k8g8_v4a16":
                if not isinstance(cache,NativeMixedKVCache) or cache.decode_backend!="native":
                    raise RuntimeError("Native mixed KV not activated")
            elif type(cache) is not PagedKVCache:
                raise RuntimeError("Expected ordinary FP16 paged cache")
            print(f"V2 profile ready: {p['profile']}; INT4={n4}; INT8={len(i8)}; KV={kv}",flush=True)

    return ProfileWorker


def engine_main(p,connection):
    """Entry point of the separate engine process."""
    configure(p)
    from isocline_infer.server.config import ServerConfig
    from isocline_infer.server.engine_process import run_engine
    run_engine(profile_worker(p)(ServerConfig(**p["config"])),connection)


def serve(p):
    configure(p)
    # All Isocline Infer and CUDA imports are intentionally after configuration.
    import uvicorn
    from isocline_infer.server.config import ServerConfig
    from isocline_infer.server.app import create_app
    if sys.platform=="win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    if p.get("engine_process"):
        # CUDA is only ever initialized in the engine process.
        from isocline_infer.server.engine_process import EngineProcessWorker
        factory=lambda cfg:EngineProcessWorker(cfg,engine_main,(p,))
    else:
        factory=profile_worker(p)
    cfg=ServerConfig(**p["config"])
    uvicorn.run(create_app(cfg,worker_factory=factory),host=cfg.host,port=cfg.port,
                loop="asyncio",workers=1,access_log=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",choices=PROFILES,default="small-fp16")
    parser.add_argument("--model-path")
    parser.add_argument("--dispatch",default="int4_dispatch_sm86_g64.json")
    parser.add_argument("--checkpoint",default="checkpoints/isocline_infer_v9/gptq_block")
    parser.add_argument("--port",type=int,default=8000)
    parser.add_argument("--startup-trace",action="store_true",help="Emit opt-in startup breadcrumbs")
    parser.add_argument("--engine-process",action="store_true",help="Run the engine in its own process, apart from HTTP")
    parser.add_argument("--dry-run",action="store_true",help="Validate local assets and print settings without CUDA")
    a=parser.parse_args()
    try:
        p=plan(a.profile,a.model_path,a.dispatch,a.checkpoint,a.port)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        parser.error(str(exc))
    p["engine_process"]=p.get("engine_process",False) or a.engine_process
    if a.startup_trace:
        p["environment"]["ISOCLINE_INFER_STARTUP_TRACE"] = "1"
    print(json.dumps(p,indent=2),flush=True)
    if not a.dry_run:
        serve(p)


if __name__=="__main__":
    main()
