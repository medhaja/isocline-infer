"""Compare separate FP16 SiLU/multiply with fused CUDA, using graph replay."""
import statistics
import torch
import torch.nn.functional as F
from isocline_infer.kernels.fused_swiglu import load_extension

OPS = 128
WARMUP = 30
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


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    kernel = load_extension()
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
    print(f"FP16 | {OPS} operations/graph | {REPLAYS} replays | {REPEATS} repeats")
    print("Rows | Width | Separate us | Fused us | Speedup | Saved us | Verified")
    for width in (4864, 11008):
        for rows in (1, 4, 8, 16, 32, 64, 128):
            gate = torch.randn(rows, 1, width, device="cuda", dtype=torch.float16)
            up = torch.randn_like(gate)
            sg, so = capture(lambda: F.silu(gate) * up)
            fg, fo = capture(lambda: kernel.forward(gate, up))
            for _ in range(3):
                gate.copy_(torch.randn_like(gate))
                up.copy_(torch.randn_like(up))
                sg.replay()
                fg.replay()
                torch.cuda.synchronize()
                expected = F.silu(gate) * up
                torch.testing.assert_close(so, expected, atol=0, rtol=0)
                torch.testing.assert_close(fo, expected, atol=2e-3, rtol=2e-3)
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
