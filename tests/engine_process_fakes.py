"""CPU stand-in for the GPU: real worker, scheduler and allocator, stub maths."""
import os
import time
from types import SimpleNamespace

from isocline_infer.server.worker import InferenceWorker

DECODE_MS = "FAKE_ENGINE_DECODE_MS"
PREFILL_MS = "FAKE_ENGINE_PREFILL_MS"
CRASH_AFTER = "FAKE_ENGINE_CRASH_AFTER"
FLAGS = ("PACKED_BATCH_METADATA", "COMPACT_DECODE_METADATA", "VECTORIZED_DECODE", "BLOCK_TABLE_GQA",
         "BLOCK_TABLE_GQA_GRAPH", "EXPERIMENTAL_RAGGED_BLOCK_GRAPH", "EXPERIMENTAL_DYNAMIC_BLOCK_GRAPH",
         "GRAPH_GREEDY")


class FakeGpuWorker(InferenceWorker):

    def _initialize(self):
        import torch
        from isocline_infer.config import ModelConfig
        from isocline_infer.engine.batch_executor import BatchedModelExecutor
        from isocline_infer.engine.scheduler import ContinuousBatchingScheduler
        from isocline_infer.engine.scheduler_config import SchedulerConfig
        if os.environ.get(CRASH_AFTER) == "startup":
            raise RuntimeError("fake startup failure")
        for flag in FLAGS:
            os.environ["ISOCLINE_INFER_" + flag] = "1"
        os.environ["ISOCLINE_INFER_EXPERIMENTAL_GRAPH_COVERAGE"] = "complete"
        torch.set_num_threads(1)

        class Gpu:
            """Runs queued work in the background, strictly in order."""
            free_at = 0.

            @classmethod
            def queue(cls, seconds):
                cls.free_at = max(cls.free_at, time.perf_counter()) + seconds
                return cls.free_at

            @staticmethod
            def wait(until):
                time.sleep(max(0., until - time.perf_counter()))

        torch.cuda.synchronize = lambda *a, **k: Gpu.wait(Gpu.free_at)
        decode, prefill = float(os.environ.get(DECODE_MS, 1)), float(os.environ.get(PREFILL_MS, 1))
        crash, steps = int(os.environ.get(CRASH_AFTER, 0)), [0]

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1, dtype=torch.float16))
                # Tiny KV geometry; vocabulary matches the test tokenizer.
                self.config = ModelConfig(vocab_size=8000, hidden_size=32, num_hidden_layers=1,
                                          num_attention_heads=4, num_key_value_heads=2)

            def forward_batch(self, batch, cache, **_):
                steps[0] += 1
                if crash and steps[0] > crash:
                    raise RuntimeError("fake GPU failure")
                rows = batch.last_indices.numel()
                Gpu.queue((decode if batch.num_tokens == rows else prefill) / 1000)
                last = batch.input_ids[0].index_select(0, batch.last_indices)
                logits = torch.zeros(rows, 400)
                logits[torch.arange(rows), 300 + (last * 7 + batch.positions[batch.last_indices]) % 90] = 1
                return logits

        from isocline_infer.models.tokenizer import Tokenizer
        self.tokenizer = Tokenizer(self.config.model_path)
        self.model = Model()

        class Executor(BatchedModelExecutor):
            def queue_read(self, tokens):
                return tokens, Gpu.free_at

            def read_tokens(self, handle):
                Gpu.wait(handle[1])
                return handle[0].tolist()

        self.executor = Executor(self.model, num_blocks=self.config.num_blocks, block_size=16)
        for name in ("packed_batch_metadata", "compact_decode_metadata", "block_table_decode"):
            setattr(self.executor, name, True)
        self.scheduler = ContinuousBatchingScheduler(
            self.executor, SimpleNamespace(stop_token_ids=set()),
            SchedulerConfig(max_running_requests=self.config.max_running_requests,
                            max_batched_tokens=self.config.max_batched_tokens,
                            prefill_chunk_size=self.config.prefill_chunk_size,
                            enable_prefix_cache=self.config.enable_prefix_cache))


def fake_engine(config, connection):
    from isocline_infer.server.engine_process import run_engine
    run_engine(FakeGpuWorker(config), connection)


def make_tokenizer(folder):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {c: i for i, c in enumerate(alphabet)}
    backend = Tokenizer(models.BPE(vocab={**vocab, **{a + b: 256 + i for i, (a, b) in enumerate(
        (a, b) for a in alphabet[60:75] for b in alphabet[60:75])}}, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend)
    tok.chat_template = "{% for m in messages %}{{m['role']}}: {{m['content']}}\n{% endfor %}"
    tok.save_pretrained(str(folder))
