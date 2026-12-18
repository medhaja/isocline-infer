"""Compare warmed eager and captured RMSNorm using CUDA events."""
import statistics
import torch
from isocline_infer.models.normalization import RMSNorm


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    print(torch.__version__, torch.cuda.get_device_name())
    for rows in (1, 8, 32, 128, 256):
        x = torch.randn(rows, 896, device="cuda", dtype=torch.float16)
        norm = RMSNorm(896).cuda().half()
        norm.weight.uniform_(0.1, 2.0)
        results = {}
        for fused in (False, True):
            norm.use_fused = fused
            for _ in range(30): norm(x)
            torch.cuda.synchronize()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3): norm(x)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                output = norm(x)
            torch.cuda.synchronize()
            for mode, fn in (("eager", lambda: norm(x)), ("graph", graph.replay)):
                for _ in range(20): fn()
                torch.cuda.synchronize()
                samples = []
                for _ in range(5):
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(200): fn()
                    end.record()
                    end.synchronize()
                    samples.append(start.elapsed_time(end) * 1000 / 200)
                results[fused, mode] = statistics.median(samples)
            if not fused:
                expected = output.clone()
            else:
                torch.testing.assert_close(output, expected, atol=3e-3, rtol=3e-3)
        for mode in ("eager", "graph"):
            a, b = results[False, mode], results[True, mode]
            print(f"rows={rows:3} {mode:5} reference={a:.3f} us fused={b:.3f} us speedup={a/b:.3f}x")


if __name__ == "__main__":
    main()
