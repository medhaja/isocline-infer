"""Compare two kernels (add + native RMSNorm) vs one fused kernel."""
import statistics

import torch

from isocline_infer.kernels.rmsnorm import load_extension as load_rmsnorm
from isocline_infer.kernels.fused_residual_rmsnorm import load_extension as load_fused

EPS = 1e-6
WARMUP = 30
OPS = 128
REPLAYS = 200
REPEATS = 7


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(WARMUP):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(OPS):
            output = fn()
    return graph, output


def measure(graph):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(REPLAYS):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (REPLAYS * OPS)


def verify(graph, output, x, residual, w):
    graph.replay()
    summed = x + residual
    f = summed.float()
    normalized = (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + EPS)).to(x.dtype) * w
    torch.testing.assert_close(output[0], summed, atol=0, rtol=0)
    torch.testing.assert_close(output[1], normalized, atol=5e-3, rtol=5e-3)


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    rms, fused = load_rmsnorm(), load_fused()
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
    print(f"FP16 | {OPS} operation pairs/graph | {REPLAYS} replays | {REPEATS} repeats")
    print("Rows | Width | Separate us | Fused us | Speedup | Saved us | Verified")
    for width in (896, 4096):
        for rows in (1, 4, 8, 16, 32, 64, 128):
            x = torch.randn(rows, 1, width, device="cuda", dtype=torch.float16)
            residual = torch.randn_like(x)
            w = torch.rand(width, device=x.device, dtype=x.dtype) + 0.5

            def separate():
                summed = x + residual
                return summed, rms.forward(summed, w, EPS)

            def combined():
                return fused.forward(x, residual, w, EPS)

            sg, so = capture(separate)
            fg, fo = capture(combined)
            for _ in range(3):
                x.copy_(torch.randn_like(x))
                residual.copy_(torch.randn_like(residual))
                verify(sg, so, x, residual, w)
                verify(fg, fo, x, residual, w)
            for _ in range(WARMUP):
                sg.replay()
                fg.replay()
            torch.cuda.synchronize()
            st, ft = [], []
            for i in range(REPEATS):
                if i % 2 == 0:
                    st.append(measure(sg))
                    ft.append(measure(fg))
                else:
                    ft.append(measure(fg))
                    st.append(measure(sg))
            a, b = statistics.median(st), statistics.median(ft)
            print(f"{rows:4d} | {width:5d} | {a:11.3f} | {b:8.3f} | {a/b:7.2f}x | {a-b:8.3f} | PASS", flush=True)
            del sg, so, fg, fo
    print("Benchmark completed.")


if __name__ == "__main__":
    main()
