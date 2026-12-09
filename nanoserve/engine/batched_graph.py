"""Experimental, exact-batch-size CUDA graphs over the shared paged KV pool.

Only all-single-token batches with existing history are eligible. Allocation,
copy-on-write, scheduling, sampling and commit remain outside the graph.
"""
import os
import time
from dataclasses import dataclass

import torch

from nanoserve.engine.batch import PackedBatch


BATCH_SIZES = (1, 2, 4, 8, 16, 32)
CONTEXT_BUCKETS = (64, 128, 256, 512)


def graph_key(batch):
    n = len(batch.segments)
    if n not in BATCH_SIZES or n != batch.num_tokens:
        return None
    lengths = []
    for i, segment in enumerate(batch.segments):
        if (segment.start != i or segment.query_length != 1
                or segment.past_length <= 0
                or segment.read_slots.numel() != segment.past_length + 1):
            return None
        lengths.append(segment.past_length + 1)
    width = next((w for w in CONTEXT_BUCKETS if w >= max(lengths)), None)
    if width is None or n * width > 2 * sum(lengths) and width > 64:
        return None
    return n, width


def prepare_slots(batch, width):
    """Pad using a valid historical slot, never an uninitialized cache slot."""
    rows = []
    lengths = []
    for segment in batch.segments:
        slots = segment.read_slots
        length = slots.numel()
        if not 0 < length <= width:
            raise ValueError("Invalid graph context length")
        rows.append(torch.cat((slots, slots[:1].expand(width - length))))
        lengths.append(length)
    padded = torch.stack(rows)
    valid = torch.arange(width, device=padded.device)[None, :] < torch.tensor(
        lengths, device=padded.device, dtype=torch.long
    )[:, None]
    return padded.reshape(-1), valid


@dataclass
class GraphEntry:
    batch: PackedBatch
    slots: torch.Tensor
    valid: torch.Tensor
    graph: object = None
    logits: torch.Tensor = None


class BatchedDecodeGraphs:
    def __init__(self, model, cache, device):
        self.model = model
        self.cache = cache
        self.device = device
        self.entries = {}
        self.max_graphs = max(0, int(os.environ.get("NANOSERVE_MAX_DECODE_GRAPHS", "6")))
        self.captures = 0
        self.replays = 0
        self.fallbacks = 0
        self.capture_ms = 0.0

    def stats(self):
        return {
            "captures": self.captures,
            "replays": self.replays,
            "fallbacks": self.fallbacks,
            "capture_ms": self.capture_ms,
            "keys": [f"{n}x{w}" for n, w in self.entries],
        }

    def _new_entry(self, batch, slots, valid):
        # All static tensors have stable addresses for the life of the graph.
        static = PackedBatch(
            input_ids=batch.input_ids.clone(),
            positions=batch.positions.clone(),
            write_slots=batch.write_slots.clone(),
            last_indices=batch.last_indices.clone(),
            segments=[],  # Explicit decode metadata bypasses segment iteration.
        )
        return GraphEntry(static, slots.clone(), valid.clone())

    def _forward(self, entry):
        return self.model.forward_batch(
            entry.batch, self.cache, decode_metadata=(entry.slots, entry.valid)
        )

    def _capture(self, entry):
        # Warmup writes only the already reserved, private append slots of this
        # batch. No logical lengths are committed until the executor returns.
        start = time.perf_counter()
        current = torch.cuda.current_stream(self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._forward(entry)
        current.wait_stream(stream)
        torch.cuda.synchronize(self.device)
        entry.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(entry.graph, stream=stream):
            entry.logits = self._forward(entry)
        torch.cuda.synchronize(self.device)
        self.capture_ms += (time.perf_counter() - start) * 1000
        self.captures += 1

    @torch.inference_mode()
    def try_forward(self, batch):
        key = graph_key(batch)
        if key is None or (key not in self.entries and len(self.entries) >= self.max_graphs):
            self.fallbacks += 1
            return None
        slots, valid = prepare_slots(batch, key[1])
        entry = self.entries.get(key)
        if entry is None:
            entry = self._new_entry(batch, slots, valid)
            # Capture failures propagate: do not silently continue after a CUDA
            # error. Existing executor rollback and synchronization handle it.
            self._capture(entry)
            self.entries[key] = entry
            print(f"DECODE GRAPH CAPTURE | Batch={key[0]} | Width={key[1]}", flush=True)
        else:
            entry.batch.input_ids.copy_(batch.input_ids)
            entry.batch.positions.copy_(batch.positions)
            entry.batch.write_slots.copy_(batch.write_slots)
            entry.batch.last_indices.copy_(batch.last_indices)
            entry.slots.copy_(slots)
            entry.valid.copy_(valid)
        entry.graph.replay()
        self.replays += 1
        # Preserve the eager API: later replays cannot overwrite returned logits.
        return entry.logits.clone()
