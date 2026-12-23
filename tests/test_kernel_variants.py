"""Serving must not compile a new attention kernel for every batch shape."""
import pytest
import torch

pytest.importorskip("triton")

from isocline_infer.kernels.block_table_gqa import _block_gqa, block_table_gqa  # noqa: E402
from isocline_infer.kernels.mixed_prefill_gqa import _prefill  # noqa: E402
from isocline_infer.kernels.prefill_rope_write import _rope_write  # noqa: E402


@pytest.mark.parametrize("kernel,runtime,metadata", [
    (_block_gqa, ("B", "QH64"), ("TABLE", "LENS")),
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
def test_one_kernel_serves_every_row_count_exactly():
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
