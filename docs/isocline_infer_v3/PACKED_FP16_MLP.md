# Experimental packed FP16 gate/up and SwiGLU

Qwen2.5-0.5B contains 24 MLPs with two separate 896x4864 expansion
projections followed by SwiGLU and a 4864x896 down projection. Combine
gate and up into one cuBLAS FP16 operation, then read the two halves of
each packed row directly in a native CUDA half2 activation kernel.
No extra contiguous gate/up copies and no persistent duplicated weight
storage. The native packed activation intentionally matches the original
fused_swiglu_v1 expf formula, FP16 intermediate SiLU rounding and half2
multiplication. GEMM algorithm/reduction changes may still affect logits.

The explicit preparation routine freezes the packed weights and replaces
the two original named Linear Parameters with storage-aliasing views. Their
state_dict keys and numerical values remain unchanged. An alias mismatch
or unsupported input falls back to the original projections. Normal model
loads never prepare or activate this path. The current experiment toggles
it only after baseline prefill, before capture, with exact rows 64/128/256
on SM86 FP16 Qwen. Do not mutate model weights or toggle the mode while
replaying an existing graph. The counter records Python execution/capture,
not GPU replays.

Run `benchmarks.run_linux_direct_block_ablation --mode packed_mlp`:
1. Capture actual MLP inputs at layers 0/12/23 on real text-derived direct
   GQA histories. Time separate vs packed gate+activation and full MLP in
   independent device graphs with bracketed reference times, and inspect
   bitwise parity and RMSE. Record the existing down projection too.
2. Compare the complete direct-block CUDA graphs in both AB/BA orders.
   Only gate/up packing changes. The original vocabulary head remains.
   Each candidate must capture twice, replay every expected decode, and
   execute exactly six packed host dispatches per layer (two warmups plus
   capture for each graph). Both arms seed histories while the new mode
   is disabled. Require bitwise probe and zero greedy mismatches; >1.05x
   repeat-qualified executor speedup. This does not waive the original
   gathered-vs-direct quality gate.

GPU tests cover exact native activation vs the original, weight aliases and
checkpoint keys, integer-exact projection, graph input refresh and stale
alias fallback. Pending owner CUDA qualification. No release profile change.
