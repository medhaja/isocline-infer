import asyncio
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from benchmarks.benchmark_cross_engine import (
    SSE, compare_reports, digest, quantile, summarize, wave, workloads,
)
from benchmarks.run_linux_fp16_comparison import (
    command, configure_linux_threading, vllm_capacity, isocline_capacity, capacity_matched,
)


def feed(state, count=4, prompt=128, finish="length"):
    state.feed('data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}', .1)
    state.feed('data: {"choices":[{"index":0,"delta":{"content":"Hello"}}]}', .2)
    state.feed('data: {"choices":[{"index":0,"delta":{"content":" world"}}]}', .4)
    state.feed('data: {"choices":[{"index":0,"delta":{},"finish_reason":"'+finish+'"}]}', .5)
    state.feed('data: {"choices":[],"usage":{"prompt_tokens":%d,"completion_tokens":%d,"total_tokens":%d}}'
               % (prompt,count,prompt+count), .6)
    state.feed("data: [DONE]", .7)
    return state.result(.8)


class WordTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return [0]*sum(len(v["content"].split()) for v in messages)


class CrossBenchTests(unittest.TestCase):
    def test_sse_good(self):
        result = feed(SSE(128, 4))
        self.assertTrue(result["full_budget"])
        self.assertEqual(result["ttft_s"], .2)
        self.assertAlmostEqual(result["post_first_s_per_token"], .2/3)
        self.assertEqual(result["completion_tokens"], 4)

    def test_sse_early(self):
        result = feed(SSE(128,4), count=2, finish="stop")
        self.assertFalse(result["full_budget"])

    def test_sse_prompt_mismatch(self):
        self.assertFalse(feed(SSE(128,4), prompt=127)["prompt_match"])

    def test_sse_missing_done(self):
        with self.assertRaises(ValueError):
            SSE(128,4).result(1)

    def test_sse_server_error(self):
        with self.assertRaises(RuntimeError):
            SSE(128,4).feed('data: {"error":"failed"}', .1)

    def test_sse_invalid_usage(self):
        with self.assertRaises(ValueError):
            feed(SSE(128,4), count=5)

    def test_summary_fixed(self):
        s = summarize([feed(SSE(128,4))]*2, 2, 2)
        self.assertTrue(s["fixed_budget_qualified"])
        self.assertEqual(s["actual_output_tps"], 4)

    def test_summary_partial(self):
        s = summarize([feed(SSE(128,4)), {"error":"timeout"}], 2, 2)
        self.assertFalse(s["fixed_budget_qualified"])
        self.assertEqual(s["failed"], 1)
        self.assertEqual(s["actual_output_tps"], 2)

    def test_summary_early(self):
        s = summarize([feed(SSE(128,4), count=2, finish="stop")], 1, 1)
        self.assertFalse(s["fixed_budget_qualified"])
        self.assertEqual(s["early_or_nonlength"], 1)

    def test_percentile(self):
        self.assertEqual(quantile([1,2,3,4], .95),4)

    def test_manifest_deterministic_exact(self):
        w = workloads(WordTokenizer(), [128], [1,2], 4, 2, 32)
        self.assertEqual(len(w),4)
        self.assertEqual(digest(w),digest(workloads(WordTokenizer(),[128],[1,2],4,2,32)))
        seen = set()
        for case in w:
            for prompt in case["warmup"]+case["requests"]:
                self.assertEqual(len(WordTokenizer().apply_chat_template(
                    prompt["messages"],True,True)),128)
                self.assertNotIn(digest(prompt),seen)
                seen.add(digest(prompt))

    def test_invalid_workload(self):
        for lengths, concurrency, requests in (([128],[3],2),([128,128],[1],4)):
            with self.assertRaises(ValueError):
                workloads(WordTokenizer(),lengths,concurrency,requests,1,32)

    def test_comparison_gate(self):
        def report(r):
            return dict(complete=True, workload_sha256="same", runs=[
                dict(prompt_tokens=128,concurrency=1,cap=4,repeat=1,summary=r)])
        good = summarize([feed(SSE(128,4))], 1, 1)
        early = summarize([feed(SSE(128,4),count=2,finish="stop")], 1, 1)
        a = compare_reports({"vllm":report(good),"isocline":report(good)})[0]
        self.assertEqual(a["isocline_over_vllm"],1)
        b = compare_reports({"vllm":report(good),"isocline":report(early)})[0]
        self.assertFalse(b["fixed_budget_qualified"])
        self.assertNotIn("isocline_over_vllm",b)
        with self.assertRaises(ValueError):
            compare_reports({"vllm":report(good),
                             "isocline":{**report(good),"workload_sha256":"different"}})


    def test_real_http_wave(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path != "/v1/chat/completions" or body["max_tokens"] != 4:
                    self.send_error(400)
                    return
                data = (
                    'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
                    'data: {"choices":[{"delta":{"content":" world"},"finish_reason":"length"}]}\n\n'
                    'data: {"choices":[],"usage":{"prompt_tokens":128,"completion_tokens":4,"total_tokens":132}}\n\n'
                    'data: [DONE]\n\n'
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        server = ThreadingHTTPServer(("127.0.0.1",0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            summary, rows = asyncio.run(wave(
                f"http://127.0.0.1:{server.server_port}", "model", 4, 2,
                [{"messages":[{"role":"user","content":"test"}],"prompt_tokens":128}]*4, 5))
            self.assertTrue(summary["fixed_budget_qualified"])
            self.assertEqual(summary["output_tokens"],16)
            self.assertEqual(len(rows),4)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_mkl_threading_layer(self):
        with patch.dict(os.environ, {"MKL_THREADING_LAYER":"INTEL",
                                     "MKL_SERVICE_FORCE_INTEL":"1"}):
            configure_linux_threading()
            self.assertEqual(os.environ["MKL_THREADING_LAYER"], "GNU")
            self.assertNotIn("MKL_SERVICE_FORCE_INTEL", os.environ)


    def test_capacity_override_ignored(self):
        log = ("Overriding num_gpu_blocks=18220 with num_gpu_blocks_override=1024\n"
               "GPU KV cache size: 291,520 tokens\n"
               "Engine 000: vllm cache_config_info with initialization after num_gpu_blocks is: 18220")
        cap = vllm_capacity(log)
        self.assertTrue(cap["verified"])
        self.assertEqual(cap["observed_blocks"],18220)
        iso = isocline_capacity({"scheduler":{"kv":{"free_blocks":1023,"used_physical_blocks":1}}})
        self.assertFalse(capacity_matched([{"engine":"vllm","capacity":cap},
                                          {"engine":"isocline","capacity":iso}]))

    def test_capacity_verified(self):
        cap = vllm_capacity("GPU KV cache size: 16,384 tokens\n"
                            "initialization after num_gpu_blocks is: 1024")
        iso = isocline_capacity({"scheduler":{"kv":{"free_blocks":1024,"used_physical_blocks":0}}})
        self.assertTrue(capacity_matched([{"engine":"vllm","capacity":cap},
                                         {"engine":"isocline","capacity":iso}]))

    def test_capacity_unverified(self):
        self.assertFalse(vllm_capacity("Overriding num_gpu_blocks=18220 with num_gpu_blocks_override=1024")["verified"])
        self.assertFalse(vllm_capacity("GPU KV cache size: 291,520 tokens\n"
                                       "initialization after num_gpu_blocks is: 1024")["verified"])
        self.assertFalse(isocline_capacity({})["verified"])

    def test_vllm_flags(self):
        cmd = command("vllm","/model",8011)
        self.assertEqual(cmd[cmd.index("--num-gpu-blocks-override")+1],"1024")
        self.assertIn("--no-enable-prefix-caching",cmd)
        self.assertIn("--generation-config",cmd)


if __name__ == "__main__":
    unittest.main()
