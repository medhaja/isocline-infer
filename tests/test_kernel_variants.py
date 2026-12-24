"""Serving must not compile a new attention kernel for every batch shape."""
import pytest
import torch

pytest.importorskip("triton")

from isocline_infer.kernels.block_table_gqa import (  # noqa: E402
    LOOP_FLAG, LOOPS, _block_gqa, _block_gqa_loop, block_table_gqa, loop_shape)
from isocline_infer.kernels.mixed_prefill_gqa import _prefill  # noqa: E402
from isocline_infer.kernels.prefill_rope_write import _rope_write  # noqa: E402


@pytest.mark.parametrize("kernel,runtime,metadata", [
    (_block_gqa, ("B", "QH64"), ("TABLE", "LENS")),
    (_block_gqa_loop, ("B", "QH64"), ("TABLE", "LENS")),
    (_prefill, ("ROWS",), ("TABLE", "DESC", "TILES")),
    (_rope_write, ("T",), ("SLOTS",))])
def test_changing_shapes_are_runtime_arguments(kernel, runtime, metadata):
    params = {p.name: p for p in kernel.params}
    for name in runtime:
        assert not params[name].is_constexpr and params[name].do_not_specialize
    for name in metadata:
        assert params[name].do_not_specialize_on_alignment


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 6),
                    reason="SM86 required")
@pytest.mark.parametrize("loop", ("0", "64x4"))
def test_one_kernel_serves_every_row_count_exactly(monkeypatch, loop):
    monkeypatch.setenv(LOOP_FLAG, loop)
    from triton.runtime.jit import JITFunction
    rows, blocks = 96, 8
    g = torch.Generator("cuda").manual_seed(4)
    kv = [torch.randn(rows * blocks + 3, 16, 2, 64, device="cuda", generator=g).half() for _ in range(2)]
    q = torch.randn(1, 14, rows, 64, device="cuda", generator=g).half()
    table = torch.randperm(rows * blocks, device="cuda", generator=g).view(rows, blocks)
    lengths = torch.randint(1, blocks * 16 + 1, (rows,), device="cuda", generator=g)
    compiled = []
    previous = JITFunction.compiled_hook
    with torch.inference_mode():
        full = block_table_gqa(q, *kv, table, lengths)
        try:
            JITFunction.compiled_hook = lambda *a, **k: compiled.append(1)
            for n in (1, 2, 16, 17, 31, 47, 64, 95):
                for shift in (0, 1):  # metadata aligned to 16 bytes, then only 8
                    flat = torch.cat((lengths.new_zeros(shift), table[:n].reshape(-1), lengths[:n]))
                    out = block_table_gqa(q[:, :, :n].contiguous(), *kv,
                                          flat[shift:shift + n * blocks].view(n, blocks), flat[shift + n * blocks:])
                    # Each row is computed independently of how many others there are.
                    assert torch.equal(out, full[:, :, :n]), (n, shift)
        finally:
            JITFunction.compiled_hook = previous
    assert not compiled


def test_loop_setting(monkeypatch):
    monkeypatch.delenv(LOOP_FLAG, raising=False)
    assert loop_shape() is None
    monkeypatch.setenv(LOOP_FLAG, "64x4")
    assert loop_shape() == (64, 4)
    monkeypatch.setenv(LOOP_FLAG, "1")
    with pytest.raises(ValueError):
        loop_shape()


def test_benchmark_passes_the_loop_setting_to_the_server():
    from benchmarks.run_linux_high_concurrency_http import geometry, launch_command
    g = geometry(256, 128, 128)
    on = launch_command("isocline_complete", "model", 8000, g, attention_loop="64x4")
    assert on[on.index("--attention-loop") + 1] == "64x4"
    assert "--attention-loop" not in launch_command("isocline_complete", "model", 8000, g)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 6),
                    reason="SM86 required")
def test_loops_are_at_least_as_accurate_as_one_pass(monkeypatch):
    from benchmarks.run_linux_attention_loop import exact, inputs
    with torch.inference_mode():
        for rows, width in ((37, 64), (64, 512)):
            data = inputs(torch, rows, width, blocks=4096)
            lengths = data[-1]
            lengths[:5] = torch.tensor([1, 16, 17, width - 1, width], device="cuda")
            want, error = exact(torch, *data), {}
            for name in LOOPS:
                monkeypatch.setenv(LOOP_FLAG, name)
                got = block_table_gqa(*data, warps=8).float()
                assert torch.isfinite(got).all()
                error[name] = float((got - want).abs().mean())
            assert max(error.values()) <= 1.05 * error["0"] < 1e-2, error
