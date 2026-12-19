"""Common OpenAI-compatible SSE client. No engine-specific metrics endpoint."""
import argparse
import asyncio
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
MODEL = "qwen2.5-0.5b"
WORDS = ("memory bandwidth cache processor parallel pipeline thread latency "
         "storage scheduling computation vector register kernel hardware "
         "instruction throughput buffer synchronization allocation efficiency "
         "network data algorithm performance execution architecture").split()


def quantile(values, q):
    if not values or not 0 < q <= 1:
        raise ValueError("Invalid quantile")
    return sorted(values)[math.ceil(q * len(values)) - 1]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def save(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def make_prompt(tokenizer, target, seed):
    rng = random.Random(seed)
    prefix = (f"Reference {seed}. Write a detailed technical article of at least "
              "300 words about GPU inference engineering. Explain these concepts "
              "in complete paragraphs, with examples: ")
    terms = [rng.choice(WORDS) for _ in range(target + 16)]

    def messages(n):
        return [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": prefix + " ".join(terms[:n])}]

    def length(msg):
        return len(tokenizer.apply_chat_template(msg, tokenize=True, add_generation_prompt=True))

    # Search around the estimated filler length. Verify exactly rather than
    # assuming one English word corresponds to one tokenizer token.
    n = max(0, target - length(messages(0)))
    seen = set()
    for _ in range(16):
        if n in seen or not 0 <= n <= len(terms):
            break
        seen.add(n)
        msg = messages(n)
        actual = length(msg)
        if actual == target:
            return dict(messages=msg, prompt_tokens=actual)
        n += target - actual
    for n in range(len(terms) + 1):
        msg = messages(n)
        if length(msg) == target:
            return dict(messages=msg, prompt_tokens=target)
    raise ValueError(f"Cannot form exactly {target} chat tokens for seed {seed}")


def workloads(tokenizer, lengths, concurrencies, requests, repeats, cap):
    if min([*lengths, *concurrencies, requests, repeats, cap]) <= 0:
        raise ValueError("Positive workload sizes required")
    if len(set(lengths)) != len(lengths) or len(set(concurrencies)) != len(concurrencies):
        raise ValueError("Duplicate workload cases")
    if max(concurrencies) > requests:
        raise ValueError("Concurrency must not exceed request count")
    results = []
    seed = 10000
    for length in lengths:
        for concurrency in concurrencies:
            for repeat in range(1, repeats + 1):
                # Different prompts per warmup/trial; identical manifest for engines.
                warmup_count = concurrency
                prompts = [make_prompt(tokenizer, length, seed+i)
                           for i in range(requests+warmup_count)]
                seed += requests + warmup_count
                results.append(dict(id=f"p{length}_c{concurrency}_r{repeat}",
                                    prompt_tokens=length, concurrency=concurrency,
                                    repeat=repeat, cap=cap, warmup=prompts[:warmup_count],
                                    requests=prompts[warmup_count:]))
    return results


class SSE:
    """Strict usage and termination validation shared across engines."""
    def __init__(self, expected_prompt, cap):
        self.expected_prompt, self.cap = expected_prompt, cap
        self.first = self.last = None
        self.finish = self.usage = None
        self.done = False
        self.content = []

    def feed(self, line, elapsed):
        if not line.startswith("data:"):
            return
        raw = line[5:].strip()
        if raw == "[DONE]":
            self.done = True
            return
        event = json.loads(raw)
        if "error" in event:
            raise RuntimeError(f"Server error: {event['error']}")
        if event.get("usage") is not None:
            self.usage = event["usage"]
        for choice in event.get("choices", []):
            if choice.get("index", 0) != 0:
                raise ValueError("Unexpected additional choice")
            content = choice.get("delta", {}).get("content")
            if content:
                if not isinstance(content, str):
                    raise ValueError("Invalid text delta")
                self.content.append(content)
                if self.first is None:
                    self.first = elapsed
                self.last = elapsed
            if choice.get("finish_reason") is not None:
                self.finish = choice["finish_reason"]

    def result(self, elapsed):
        if not self.done or self.first is None or self.usage is None:
            raise ValueError("Incomplete SSE stream (missing text, usage or DONE)")
        if self.finish not in ("stop", "length"):
            raise ValueError(f"Unexpected finish reason {self.finish}")
        prompt = self.usage["prompt_tokens"]
        completion = self.usage["completion_tokens"]
        total = self.usage["total_tokens"]
        if any(type(v) is not int for v in (prompt, completion, total)):
            raise ValueError("Token counts must be integers")
        if not 0 < completion <= self.cap or prompt+completion != total:
            raise ValueError("Inconsistent token usage")
        if not 0 <= self.first <= self.last <= elapsed:
            raise ValueError("Inconsistent stream timing")
        return dict(prompt_tokens=prompt, expected_prompt_tokens=self.expected_prompt,
                    prompt_match=prompt == self.expected_prompt,
                    completion_tokens=completion, finish_reason=self.finish,
                    full_budget=completion == self.cap and self.finish == "length",
                    ttft_s=self.first, last_content_s=self.last, latency_s=elapsed,
                    post_first_s_per_token=(self.last-self.first)/(completion-1)
                    if completion > 1 else None,
                    text_sha256=hashlib.sha256("".join(self.content).encode()).hexdigest())


def summarize(rows, elapsed, requested):
    if elapsed <= 0 or requested <= 0 or len(rows) != requested:
        raise ValueError("Invalid trial duration or result count")
    good = [r for r in rows if "error" not in r]
    tokens = sum(r["completion_tokens"] for r in good)
    def stats(field):
        values = [r[field] * 1000 for r in good if r[field] is not None]
        return dict(p50_ms=statistics.median(values), p95_ms=quantile(values, .95)) if values else None
    return dict(requested=requested, successful=len(good), failed=requested-len(good),
                elapsed_s=elapsed, output_tokens=tokens,
                input_tokens=sum(r["prompt_tokens"] for r in good),
                actual_output_tps=tokens/elapsed,
                request_rate=len(good)/elapsed,
                prompt_mismatches=sum(not r["prompt_match"] for r in good),
                early_or_nonlength=sum(not r["full_budget"] for r in good),
                fixed_budget_qualified=len(good)==requested and
                all(r["prompt_match"] and r["full_budget"] for r in good),
                ttft=stats("ttft_s"), latency=stats("latency_s"),
                post_first_per_token=stats("post_first_s_per_token"))


async def wave(base_url, model, cap, concurrency, requests, timeout):
    import httpx
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(base_url=base_url, trust_env=False,
            timeout=httpx.Timeout(timeout), limits=httpx.Limits(
                max_connections=concurrency, max_keepalive_connections=concurrency)) as client:
        async def one(index, prompt):
            async with sem:
                start = time.perf_counter()
                state = SSE(prompt["prompt_tokens"], cap)
                body = dict(model=model, messages=prompt["messages"], temperature=0,
                            top_p=1, n=1, max_tokens=cap, stream=True,
                            stream_options={"include_usage": True})
                try:
                    async with client.stream("POST", "/v1/chat/completions", json=body) as r:
                        if r.status_code != 200:
                            raise RuntimeError(f"HTTP {r.status_code}: {(await r.aread())[:1024]!r}")
                        async for line in r.aiter_lines():
                            state.feed(line, time.perf_counter()-start)
                            if state.done:
                                break
                    return dict(index=index, **state.result(time.perf_counter()-start))
                except Exception as exc:
                    return dict(index=index, error=repr(exc))
        start = time.perf_counter()
        rows = await asyncio.gather(*(one(i, prompt) for i, prompt in enumerate(requests)))
        return summarize(rows, time.perf_counter()-start, len(requests)), rows


async def benchmark(base_url, model, manifest, output, timeout=180, *, checkpoint=None):
    report = dict(schema=1, workload_sha256=digest(manifest), runs=[], complete=False)
    for case in manifest["cases"]:
        warm, warm_rows = await wave(base_url, model, case["cap"], case["concurrency"],
                                     case["warmup"], timeout)
        trial = {k:v for k,v in case.items() if k not in ("warmup", "requests")}
        trial["warmup"] = warm
        if warm["failed"] or warm["prompt_mismatches"]:
            trial["warmup_rows"] = warm_rows
            trial["error"] = "Warmup failed or prompt tokens mismatched"
            report["runs"].append(trial)
            save(output, report)
            raise RuntimeError(trial["error"])
        if checkpoint is not None:
            checkpoint(case, "after_warmup")
        summary, rows = await wave(base_url, model, case["cap"], case["concurrency"],
                                   case["requests"], timeout)
        trial.update(summary=summary, rows=rows)
        report["runs"].append(trial)
        print(json.dumps({"case":case["id"], **summary}, allow_nan=False), flush=True)
        save(output, report)
        if summary["failed"] or summary["prompt_mismatches"]:
            raise RuntimeError("Request failures or unequal prompt token counts; see report")
        if checkpoint is not None:
            checkpoint(case, "after_measured")
    report["complete"] = True
    report["all_fixed_budget"] = all(r["summary"]["fixed_budget_qualified"] for r in report["runs"])
    save(output, report)
    return report



def compare_reports(reports):
    """Report speed ratios only when both engines completed the exact budget."""
    if len(reports) < 2:
        return []
    if any(not r.get("complete") for r in reports.values()):
        raise ValueError("Incomplete engine reports")
    if len({r["workload_sha256"] for r in reports.values()}) != 1:
        raise ValueError("Workload digest mismatch")
    def groups(report):
        result = {}
        for run in report["runs"]:
            key = (run["prompt_tokens"], run["concurrency"], run["cap"])
            result.setdefault(key, []).append(run)
        return result
    grouped = {name:groups(r) for name,r in reports.items()}
    if any(set(g) != set(next(iter(grouped.values()))) for g in grouped.values()):
        raise ValueError("Case mismatch across engines")
    rows = []
    for key in sorted(next(iter(grouped.values()))):
        trials = {name:g[key] for name,g in grouped.items()}
        if len({tuple(sorted(x["repeat"] for x in runs)) for runs in trials.values()}) != 1:
            raise ValueError("Repeat mismatch")
        qualified = all(r["summary"]["fixed_budget_qualified"]
                        for runs in trials.values() for r in runs)
        metrics = {}
        for name, runs in trials.items():
            metrics[name] = dict(
                median_actual_output_tps=statistics.median(
                    r["summary"]["actual_output_tps"] for r in runs),
                median_ttft_p50_ms=statistics.median(
                    r["summary"]["ttft"]["p50_ms"] for r in runs),
                output_tokens=sum(r["summary"]["output_tokens"] for r in runs),
                early_or_nonlength=sum(r["summary"]["early_or_nonlength"] for r in runs))
        row = dict(prompt_tokens=key[0], concurrency=key[1], cap=key[2],
                   fixed_budget_qualified=qualified, engines=metrics)
        if qualified and "vllm" in metrics and "isocline" in metrics:
            row["isocline_over_vllm"] = (metrics["isocline"]["median_actual_output_tps"] /
                                         metrics["vllm"]["median_actual_output_tps"])
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8011")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--timeout", type=float, default=180)
    args = p.parse_args()
    if args.output.exists() or args.timeout <= 0:
        p.error("New output path and positive timeout required")
    # Benchmarks are intended for loopback local inference only.
    if not args.url.startswith("http://127.0.0.1:"):
        p.error("Only local loopback HTTP endpoints are supported")
    manifest = json.loads(args.manifest.read_text())
    asyncio.run(benchmark(args.url, args.model, manifest, args.output, args.timeout))


if __name__ == "__main__":
    main()
