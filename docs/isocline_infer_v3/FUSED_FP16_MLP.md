# SM86 MLP computation and intermediate-traffic tuning

After packed cuBLAS gate/up did not qualify, test a genuinely fused
FP16 Tensor Core gate/up/SwiGLU and split-K down projection. This is a
kernel-only experiment; no serving or model dispatch is changed.

* Gate/up: two FP32 dot accumulators share the activation tile; round each
  projection to FP16, compute SiLU, round again, multiply by up. Store only
  the activated expansion rather than both projection intermediates.
  Exp and contraction order may differ from native SwiGLU and cuBLAS.
* Down: split the long contraction into independent FP32 partials; a
  reduction writes the FP16 output. No FP16 partials or atomic adds.
  Extra partial memory and reduction overhead may outweigh parallelism.
* Include the earlier packed cuBLAS as a local control only, and compare
  existing smooth W8A8 fused and unfused Tensor Core paths. Quantized
  activation scaling and output dequantization are included in timings.

Capture two real decode activation panels for layers 0, 12 and 23 at each
requested batch/context. Use independent CUDA graphs with bracketed
cuBLAS/native reference times, reverse candidate order in the second
sweep and record stage error plus propagation through the full local MLP.
Record peak extra allocated memory, GPU snapshots and calibration metadata.
Unavailable candidates are reported explicitly.

FP16 exact candidates must match both stage and propagated local output
bitwise across all six sweeps and exceed 1.05x against the faster bracket
reference, with reference drift limited to 15%. The W8A8 list is speed-only,
not a numerical quality or release gate. A locally qualified candidate
still requires full-model direct-block graph, strict generation quality,
memory and repeated serving qualification. The previously rejected cuBLAS
packing control is not a new dispatch candidate.

Run the focused tests on SM86; they verify tail handling, inspect emitted
PTX for MMA instructions, and refresh inputs under CUDA graph replay.
Run `python -m benchmarks.run_linux_fused_mlp --model-path PATH
--cases 128:256 256:256 256:512 --sources 12 --repeats 6 --output-dir DIR`.
DIR must be new. Inspect mlp.json including partial results on failures.

## Owner results (2026-12-22, commit 522f392)

17 tests passed, all candidates ran. The first gate reference bracket in
each case drifted >15%, so no gate candidate qualified by the stability
rule. Observed (not qualified) fused W8A8 64x64 gate speed ranged
2.60–3.34x (C128/256), 2.78–3.75x (C256/256), and 2.87–3.75x
(C256/512). Maximum whole-local-MLP relative RMSE was approximately
2.02–2.18%. W8A8 int_mm down was repeatably faster in all cases:
1.46–1.75x, 1.46–1.51x, 1.49–1.51x respectively. Maximum local relative
RMSE for down was 5.25–5.68%, much higher than gate. No new FP16 fused
or split-K kernel matched bitwise; split-K lost at C256. Keep all
production dispatch unchanged.
