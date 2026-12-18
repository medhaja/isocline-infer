"""Controlled quality smoke evaluation of block-diagonal GPTQ-style INT4."""
import argparse
import gc
import json
import os
import time

import torch

from benchmarks.check_mixed_precision import metrics
from benchmarks.check_native_mixed_model import forward, parity
from isocline_infer.models.int4_calibration import convert_calibrated_model
from isocline_infer.models.int4_gptq import collect_group_hessians, convert_gptq_model
from isocline_infer.models.int4_native_model import prepare_int4_backend, enable_native_model_int4
from isocline_infer.models.int4_quantization import Int4Linear, quantize_model_int4
from isocline_infer.models.mixed_quantization import quantize_mixed_model
from isocline_infer.models.native_mixed_policy import policy_for

# Hand-written, disjoint calibration and evaluation texts. This is a smoke
# test and not an unbiased or comprehensive language modelling benchmark.
CALIBRATION = [
    "Before leaving for work, Maya checked the weather forecast and packed an umbrella.",
    "The function accepts an array of numbers and returns its largest value.",
    "A solar panel converts light into electricity by means of photovoltaic cells.",
    "A patient waiting for an appointment filled out a form at the reception desk.",
    "Three boxes contain twelve pencils each. How many pencils are there altogether?",
    "When a process exits, the operating system reclaims its allocated resources.",
    "The mountain stream flowed through a narrow valley lined with pine trees.",
    "In a relational database, a foreign key refers to a row in another table.",
    "The carpenter carefully measured the length of each board before cutting it.",
    "Consider the sequence two, four, eight, sixteen. The next value is thirty-two.",
    "A compiler translates source code into a representation a machine can execute.",
    "Please summarize the following paragraph in one short sentence.",
    "The orchestra rehearsed quietly while the conductor reviewed the score.",
    "The key difference between a stack and a queue is the order of removal.",
    "A coastal ecosystem contains organisms adapted to changing tides and salinity.",
    "The customer's receipt showed a subtotal, a discount, and the final amount.",
    "def square(x):\n    return x * x\n\nprint(square(7))",
    "An application can reduce latency by storing frequently requested data in memory.",
    "The bus stopped near a small bakery where passengers bought breakfast.",
    "A decision tree partitions the data using a series of feature-based tests.",
    "Translate the following greeting into French: Good morning, how are you?",
    "When a circuit is open, current cannot flow through that path.",
    "The river slowly deposited sediment along its banks over many years.",
    "The service retries temporary failures using an increasing delay between attempts.",
    "A rectangle with width five and height nine has an area of forty-five.",
    "Write a polite message asking a colleague to reschedule the meeting.",
    "The photographer adjusted the aperture to control the depth of field.",
    "All requests to this endpoint must include a valid identifier in the JSON body.",
    "The librarian arranged the returned books according to their classification.",
    "If the input list is empty, the function should return an empty list.",
    "A greenhouse retains heat and can support plants during colder months.",
    "The team inspected the graph and noticed an unexpected decrease in throughput.",
]

HOLDOUT = [
    "The bakery sold its last loaf of bread just before the shop closed.",
    "A semaphore limits the number of threads that can enter a critical section.",
    "How many minutes are there in three and a half hours?",
    "A glacier moves gradually downhill under the influence of its own weight.",
    "Write a Python function that reverses a string without using a loop.",
    "The architect presented two alternative floor plans for the new building.",
    "Explain why using a cache may reduce the number of database queries.",
    "At dawn, the fisherman untied the boat and sailed into the quiet harbour.",
    "The sum of the first five positive integers is fifteen.",
    "A socket provides an endpoint for communication between computer processes.",
    "What is the difference between a conductor and an electrical insulator?",
    "The audience waited in silence until the lights illuminated the stage.",
    "def count_items(items):\n    result = {}\n    for item in items:",
    "Convert the sentence to the past tense: She walks to the market.",
    "The evaporation of water from wetlands can influence the local climate.",
    "A scheduler decides which available tasks should receive processing time.",
    "Please explain what happens to the volume of a gas when it is compressed.",
    "The company distributed a revised agenda before the afternoon workshop.",
    "Calculate the remaining balance after subtracting twenty-seven from ninety.",
    "A test should cover boundary cases as well as the common successful path.",
]


def emit(**record):
    print(json.dumps(record, allow_nan=False), flush=True)


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def load(path):
    from isocline_infer.models.weight_loader import load_model
    return load_model(path, device="cuda", dtype=torch.float16, weight_quantization="fp16")


def verify(model, mode):
    count = sum(isinstance(m, Int4Linear) for m in model.modules())
    if mode in ("maxabs_int4", "activation_weighted", "gptq_block"):
        assert count == 7 * len(model.model.layers)
    if model.config.tie_word_embeddings:
        assert model.lm_head.weight is model.model.embed_tokens.weight
    return count


@torch.no_grad()
def run(args):
    from isocline_infer.models.tokenizer import Tokenizer
    tokenizer = Tokenizer(args.model_path)
    cal = [list(tokenizer.encode(s)) for s in CALIBRATION]
    hold = [list(tokenizer.encode(s)) for s in HOLDOUT]
    assert all(len(t) > 1 for t in cal + hold)
    assert not set(map(tuple, cal)) & set(map(tuple, hold))
    emit(stage="settings", device=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
         group_size=64, damping=args.damping, row_chunk=args.row_chunk,
         calibration_prompts=len(cal), calibration_tokens=sum(map(len, cal)),
         holdout_prompts=len(hold), holdout_tokens=sum(map(len, hold)),
         teacher_forced_holdout_tokens=sum(len(t)-1 for t in hold),
         algorithm="group_block_diagonal_gptq_style", tf32=False)
    cleanup()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    model = load(args.model_path)
    verify(model, "fp16")
    torch.cuda.synchronize()
    persistent = (torch.cuda.memory_allocated()-base)/2**20
    fp_logits = forward(model, hold)
    emit(stage="result", mode="fp16", persistent_mib=persistent,
         holdout=metrics(fp_logits, fp_logits, hold))
    emit(stage="calibration_start")
    start = time.perf_counter()
    hessians = collect_group_hessians(
        model, (torch.tensor([s], dtype=torch.long, device="cuda") for s in cal), 64)
    torch.cuda.synchronize()
    emit(stage="calibration_complete", projections=len(hessians),
         hessian_cpu_mib=sum(t.numel()*t.element_size() for t in hessians.values())/2**20,
         seconds=time.perf_counter()-start,
         peak_allocated_mib=(torch.cuda.max_memory_allocated()-base)/2**20)
    del model
    cleanup()
    for mode in ("int8", "maxabs_int4", "activation_weighted", "gptq_block", "quality550"):
        emit(stage="conversion_start", mode=mode)
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        model = load(args.model_path)
        torch.cuda.synchronize()
        start = time.perf_counter()
        diag = None
        if mode == "maxabs_int4":
            quantize_model_int4(model, 64)
        elif mode in ("int8", "quality550"):
            from isocline_infer.models.mixed_quantization import PROJECTIONS
            pol = ({p:"int8" for p in PROJECTIONS} if mode == "int8" else policy_for(mode))
            quantize_mixed_model(model, pol, 64)
        elif mode == "activation_weighted":
            from isocline_infer.models.int4_calibration import projections
            moments = {key:hessians[key].diagonal(dim1=-2,dim2=-1).reshape(-1)
                       [:module.in_features].to(module.weight.device).contiguous()
                       for key, _, module in projections(model)}
            count = convert_calibrated_model(model, moments, 64)
            assert count == len(hessians)
            del moments
        else:
            def progress(key, report):
                if report["projections"] % 28 == 0:
                    emit(stage="gptq_progress", layer=key[0]+1, **report)
            diag = convert_gptq_model(model, hessians, 64, args.damping,
                                      args.row_chunk, progress)
            assert diag["projections"] == len(hessians)
            assert (diag["normalized_block_loss_after_compensation"]
                    <= diag["normalized_block_loss_before_compensation"] + 1e-6)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        n4 = verify(model, mode)
        persistent = (torch.cuda.memory_allocated()-base)/2**20
        peak = (torch.cuda.max_memory_allocated()-base)/2**20
        out = forward(model, hold)
        emit(stage="result", mode=mode, int4_projections=n4,
             persistent_mib=persistent, conversion_peak_mib=peak,
             conversion_seconds=elapsed, local_gptq_diagnostics=diag,
             holdout=metrics(fp_logits, out, hold))
        if mode == "gptq_block":
            ptrs = {k:v.data_ptr() for k,v in model.state_dict().items()}
            dispatch = prepare_int4_backend("cuda", torch.float16, 64, backend="adaptive",
                                            profile_path=args.profile)
            assert enable_native_model_int4(model, dispatch) == n4
            assert ptrs == {k:v.data_ptr() for k,v in model.state_dict().items()}
            native = forward(model, hold)
            emit(stage="native_parity", mode=mode, comparison=parity(out, native),
                 same_storage=True, holdout=metrics(fp_logits, native, hold))
            del native, dispatch
        del out, model
        cleanup()
    print("GPTQ-STYLE INT4 QUALITY EXPERIMENT COMPLETED", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path",default=None)
    p.add_argument("--profile",default="int4_dispatch_sm86_g64.json")
    p.add_argument("--damping",type=float,default=.01)
    p.add_argument("--row-chunk",type=int,default=1024)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if args.model_path is None:
        from isocline_infer.server.config import ServerConfig
        args.model_path = ServerConfig().model_path
    for flag in ("ISOCLINE_INFER_NATIVE_RMSNORM","ISOCLINE_INFER_FUSED_RESIDUAL_RMSNORM",
                 "ISOCLINE_INFER_FUSED_SWIGLU","ISOCLINE_INFER_NATIVE_PAGED_ATTENTION"):
        os.environ[flag] = "0"
    os.environ["ISOCLINE_INFER_INT4_BACKEND"] = "reference"
    os.environ["ISOCLINE_INFER_INT8_BACKEND"] = "reference"
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args)


if __name__ == "__main__":
    main()
