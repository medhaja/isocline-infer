"""Experimental, bucketed CUDA graphs over the shared paged KV pool.

Only all-single-token batches with existing history are eligible. Allocation,
copy-on-write, scheduling, commit remain outside the graph. Greedy sampling may be captured explicitly.
"""
import os
import math
import time
from collections import Counter
from dataclasses import dataclass

import torch

from isocline_infer.engine.batch import PackedBatch


BATCH_SIZES = (1, 2, 4, 8, 16, 32)
HIGH_GRAPH_SIZES = (64,128,256)
HIGH_GRAPH_FLAG = "ISOCLINE_INFER_HIGH_CONCURRENCY_GRAPH"
HIGH_GRAPH_CAP = 65536
CONTEXT_BUCKETS = (64, 128, 256, 512)
EXTENDED_CONTEXT_BUCKETS = CONTEXT_BUCKETS + (1024, 2048)


def parse_context_buckets(value):
    """Long graphs are experimental and bounded; default remains 512."""
    try:
        limit = int(value)
    except (ValueError, TypeError):
        raise ValueError("ISOCLINE_INFER_GRAPH_MAX_CONTEXT must be 512, 1024 or 2048") from None
    if limit not in (512, 1024, 2048):
        raise ValueError("ISOCLINE_INFER_GRAPH_MAX_CONTEXT must be 512, 1024 or 2048")
    return tuple(w for w in EXTENDED_CONTEXT_BUCKETS if w <= limit)


def parse_long_graph_batch(value):
    """Conservative default for memory-constrained GPUs."""
    try:
        limit = int(value)
    except (ValueError, TypeError):
        raise ValueError("ISOCLINE_INFER_LONG_GRAPH_MAX_BATCH must be 1, 2 or 4") from None
    if limit not in (1, 2, 4):
        raise ValueError("ISOCLINE_INFER_LONG_GRAPH_MAX_BATCH must be 1, 2 or 4")
    return limit


def parse_context_padding_ratio(value):
    """Accept finite ratios >= 1, or positive infinity to disable the guard."""
    ratio = float(value)
    if math.isnan(ratio) or ratio < 1:
        raise ValueError("ISOCLINE_INFER_MAX_CONTEXT_PADDING_RATIO must be >= 1 or inf")
    return ratio


def classify_graph(batch, padded=False, max_context_padding_ratio=2.0, *,
                   context_buckets=CONTEXT_BUCKETS, long_graph_max_batch=4, high_concurrency=False):
    """Return (key, reason); reasons are mutually exclusive."""
    n = len(batch.segments)
    if n == 0:
        return None, "empty_batch"
    if n != batch.num_tokens:
        return None, "prefill_or_mixed"
    lengths = []
    for i, segment in enumerate(batch.segments):
        if segment.query_length != 1 or segment.past_length <= 0:
            return None, "prefill_or_mixed"
        if segment.start != i or segment.read_slots.numel() != segment.past_length + 1:
            return None, "invalid_metadata"
        lengths.append(segment.past_length + 1)
    high = high_concurrency and n in HIGH_GRAPH_SIZES
    size = n if high else (next((b for b in BATCH_SIZES if b >= n), None)
                           if padded else (n if n in BATCH_SIZES else None))
    if size is None:
        return None, "unsupported_batch_size"
    width = next((w for w in context_buckets if w >= max(lengths)), None)
    if width is None:
        return None, "unsupported_context_length"
    # Only exact high-concurrency batch sizes, bounded uniform contexts,
    # and existing vectorized gather budget. No new long-context support.
    if high and (width>512 or size*width>HIGH_GRAPH_CAP or len(set(lengths))!=1):
        return None,"high_concurrency_limit"
    if width > CONTEXT_BUCKETS[-1] and size > long_graph_max_batch:
        return None, "long_context_batch_limit"
    if n * width > max_context_padding_ratio * sum(lengths) and width > 64:
        return None, "context_padding_limit"
    return (size, width), None


def graph_key(batch, padded=False, max_context_padding_ratio=2.0):
    return classify_graph(batch, padded, max_context_padding_ratio)[0]


def prepare_slots(batch, width):
    """Pad using a valid historical slot, never an uninitialized cache slot."""
    dense=getattr(batch,"dense_decode_slots",None)
    if dense is not None:
        n,length=dense.shape
        if n!=len(batch.segments) or not 0<length<=width:
            raise ValueError("Invalid compact graph context length")
        padded=torch.cat((dense,dense[:,:1].expand(-1,width-length)),dim=1)
        valid=(torch.arange(width,device=dense.device)[None,:]<length).expand(n,-1).contiguous()
        return padded.reshape(-1),valid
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


def prepare_padded_batch(batch, size, width, scratch):
    """Build a fixed-shape graph input, without changing real request metadata."""
    n = batch.num_tokens
    slots, valid = prepare_slots(batch, width)
    if size == n:
        return batch, slots, valid
    extra = size - n
    if extra < 0 or scratch is None or scratch.numel() < extra:
        raise ValueError("Insufficient graph scratch slots")
    dummy = scratch[:extra]
    # Each dummy row writes a distinct slot at every layer before gathering it.
    # A single valid position avoids all-masked softmax and NaNs.
    dummy_reads = dummy[:, None].expand(extra, width).reshape(-1)
    dummy_valid = torch.arange(width, device=dummy.device)[None, :] == 0
    padded = PackedBatch(
        input_ids=torch.cat((batch.input_ids, batch.input_ids.new_zeros((1, extra))), dim=1),
        positions=torch.cat((batch.positions, batch.positions.new_zeros(extra))),
        write_slots=torch.cat((batch.write_slots, dummy)),
        last_indices=torch.arange(size, device=dummy.device, dtype=torch.long),
        segments=[],
    )
    return padded, torch.cat((slots, dummy_reads)), torch.cat((valid, dummy_valid.expand(extra, width)))


@dataclass
class GraphEntry:
    batch: PackedBatch
    slots: torch.Tensor
    valid: torch.Tensor
    graph: object = None
    logits: torch.Tensor = None
    columns: torch.Tensor = None
    row_indices: torch.Tensor = None
    greedy: bool = False
    native_w8a8: bool = False
    block_metadata: object = None


@torch.inference_mode()
def update_static_metadata(entry, batch, scratch, *, fused_extension=None):
    """Refresh a captured entry in place, on the replay stream.

    Each real row gets its own historical slots and masked suffix. Each dummy
    row gets a distinct scratch write slot and exactly one valid read position.
    No device-to-host reads or changes to captured tensor addresses are needed.
    """
    n = batch.num_tokens
    size = entry.batch.num_tokens
    width = entry.valid.shape[1]
    extra = size - n
    if n <= 0 or extra < 0 or len(batch.segments) != n:
        raise ValueError("Invalid static metadata batch")
    if extra and (scratch is None or scratch.numel() < extra):
        raise ValueError("Insufficient graph scratch slots")
    lengths = [segment.read_slots.numel() for segment in batch.segments]
    if any(not 0 < length <= width for length in lengths):
        raise ValueError("Invalid graph context length")
    static = entry.batch
    flat = batch.packed_graph_metadata
    if fused_extension is not None and flat is not None and scratch is not None:
        if flat.numel() != 6*n + sum(lengths):
            raise ValueError("Invalid fused graph metadata layout")
        fused_extension.update(flat,scratch,static.input_ids,static.positions,
                               static.write_slots,static.last_indices,entry.slots,entry.valid,n)
        return True
    static.input_ids[:, :n].copy_(batch.input_ids)
    static.positions[:n].copy_(batch.positions)
    static.write_slots[:n].copy_(batch.write_slots)
    # Pure decode has one output row per input row. Padded last_indices were
    # initialized to arange(size); exact batches use the incoming indices.
    if not extra:
        static.last_indices.copy_(batch.last_indices)
    else:
        static.input_ids[:, n:].zero_()
        static.positions[n:].zero_()
        static.write_slots[n:].copy_(scratch[:extra])
        # Real indices are arange(n) for scheduler-created pure decode batches.
        # Refresh all indices in case the preceding replay was exact-size.
        static.last_indices.copy_(entry.row_indices)
    rows = entry.slots.view(size, width)
    dense=getattr(batch,"dense_decode_slots",None)
    if dense is not None and not extra:
        if tuple(dense.shape)!=(n,lengths[0]) or any(length!=lengths[0] for length in lengths):
            raise ValueError("Invalid uniform graph slots")
        length=lengths[0]
        rows[:,:length].copy_(dense)
        if length<width:
            rows[:,length:].copy_(dense[:,:1].expand(-1,width-length))
        entry.valid[:,:length].fill_(True)
        entry.valid[:,length:].fill_(False)
        return False
    for i, (segment, length) in enumerate(zip(batch.segments, lengths)):
        slots = segment.read_slots
        rows[i, :length].copy_(slots)
        if length < width:
            rows[i, length:].copy_(slots[:1].expand(width - length))
    if extra:
        rows[n:].copy_(scratch[:extra, None].expand(extra, width))
    # One small lengths transfer and a broadcast comparison, writing directly
    # into the graph-owned mask. Cached columns have fixed addresses too.
    lengths.extend([1] * extra)
    lens = torch.tensor(lengths, device=rows.device, dtype=torch.long)
    torch.lt(entry.columns[None, :], lens[:, None], out=entry.valid)
    return False


@torch.inference_mode()
def update_block_graph_metadata(entry, batch):
    """Only copy the exact physical table and lengths into graph-owned storage."""
    from isocline_infer.models.block_table_decode import BlockTableDecode
    src = batch.block_decode_metadata
    dst = entry.block_metadata
    if (not isinstance(src,BlockTableDecode) or not isinstance(dst,BlockTableDecode)
            or src.table.shape != dst.table.shape or src.lengths.shape != dst.lengths.shape
            or entry.batch.num_tokens != batch.num_tokens):
        raise ValueError("Invalid direct graph metadata geometry")
    for field in ("input_ids","positions","write_slots","last_indices"):
        getattr(entry.batch,field).copy_(getattr(batch,field))
    dst.table.copy_(src.table)
    dst.lengths.copy_(src.lengths)


@torch.inference_mode()
def update_dynamic_block_graph_metadata(entry,batch,scratch,scratch_blocks):
    """Refresh rows in place; every dummy owns one reserved physical block."""
    from isocline_infer.models.block_table_decode import BlockTableDecode
    src,dst=batch.block_decode_metadata,entry.block_metadata
    n,size=batch.num_tokens,entry.batch.num_tokens
    extra=size-n
    if (not isinstance(src,BlockTableDecode) or not isinstance(dst,BlockTableDecode)
            or not src.ragged or not dst.ragged or not 0<n<=size
            or src.table.shape!=(n,dst.table.shape[1]) or dst.table.shape[0]!=size
            or src.lengths.shape!=(n,) or dst.lengths.shape!=(size,)
            or extra>scratch.numel() or extra>scratch_blocks.numel()):
        raise ValueError("Invalid dynamic direct graph metadata")
    static=entry.batch
    static.input_ids[:,:n].copy_(batch.input_ids)
    static.positions[:n].copy_(batch.positions)
    static.write_slots[:n].copy_(batch.write_slots)
    dst.table[:n].copy_(src.table)
    dst.lengths[:n].copy_(src.lengths)
    # Static last_indices = arange(size) for trusted pure decode. The real
    # output prefix is returned; dummy tokens/positions remain internal.
    if extra:
        static.input_ids[:,n:].zero_()
        static.positions[n:].zero_()
        static.write_slots[n:].copy_(scratch[:extra])
        dst.table[n:].fill_(-1)
        dst.table[n:,0].copy_(scratch_blocks[:extra])
        dst.lengths[n:].fill_(1)


class BatchedDecodeGraphs:
    def __init__(self, model, cache, device):
        self.model = model
        self.cache = cache
        self.device = device
        self.entries = {}
        self.high_concurrency=os.environ.get(HIGH_GRAPH_FLAG,"0")=="1"
        # High graphs are supported only with plain FP16 paged cache.
        if self.high_concurrency:
            from isocline_infer.memory.paged_cache import PagedKVCache
            self.high_concurrency=(type(cache) is PagedKVCache and cache.dtype==torch.float16
                                   and torch.device(device).type=="cuda")
        self.max_context_padding_ratio = parse_context_padding_ratio(
            os.environ.get("ISOCLINE_INFER_MAX_CONTEXT_PADDING_RATIO", "2.0")
        )
        self.context_buckets = parse_context_buckets(os.environ.get("ISOCLINE_INFER_GRAPH_MAX_CONTEXT", "512"))
        self.long_graph_max_batch = parse_long_graph_batch(os.environ.get("ISOCLINE_INFER_LONG_GRAPH_MAX_BATCH", "4"))
        self.max_graphs = max(0, int(os.environ.get("ISOCLINE_INFER_MAX_DECODE_GRAPHS", "6")))
        # One memory pool for all graphs instead of one each. Graphs replay one
        # after another on one stream and each result is copied out before the
        # next replay is queued, so they can reuse the same working memory.
        self.shared_memory = os.environ.get("ISOCLINE_INFER_SHARED_GRAPH_MEMORY", "0") == "1"
        self.capture_stream = self.capture_pool = None
        self.captures = 0
        self.replays = 0
        self.fallbacks = 0
        self.capture_ms = 0.0
        self.padded = os.environ.get("ISOCLINE_INFER_PADDED_GRAPH", "0") == "1"
        self.scratch = cache.reserve_graph_scratch(max(BATCH_SIZES)) if self.padded else None
        self.reuse_metadata = os.environ.get("ISOCLINE_INFER_REUSE_GRAPH_METADATA", "0") == "1"
        self.metadata_reuse_updates = 0
        self.fused_metadata = (self.reuse_metadata and self.padded
            and torch.device(device).type == "cuda"
            and os.environ.get("ISOCLINE_INFER_PACKED_BATCH_METADATA", "0") == "1"
            and os.environ.get("ISOCLINE_INFER_FUSED_GRAPH_METADATA", "0") == "1")
        if self.fused_metadata:
            from isocline_infer.memory.paged_cache import PagedKVCache
            self.fused_metadata = type(cache) is PagedKVCache and cache.dtype == torch.float16
        from isocline_infer.models.block_table_decode import (
            FLAG, GRAPH_FLAG, dynamic_rows_enabled, DYNAMIC_SCRATCH_BLOCKS, DYNAMIC_EAGER_FLAG)
        self.block_table_graph = (self.high_concurrency and self.reuse_metadata
            and not self.fused_metadata and not self.padded
            and os.environ.get(FLAG,"0")=="1" and os.environ.get(GRAPH_FLAG,"0")=="1")
        self.dynamic_block_graph = (self.block_table_graph and dynamic_rows_enabled()
            and cache.block_size==16 and torch.cuda.get_device_capability(device)==(8,6))
        self.dynamic_eager_fallback = (self.dynamic_block_graph
            and os.environ.get(DYNAMIC_EAGER_FLAG,"0")=="1")
        from isocline_infer.models.exact_fallback_graph import capacity,ExactFallbackAdmission
        from isocline_infer.models.block_table_decode import coverage_mode
        # Preserve the reference bucket policy and its independent quota.
        exact_cap=capacity() if self.dynamic_block_graph and coverage_mode()=="off" else 0
        self.exact_fallback=ExactFallbackAdmission(exact_cap)
        self.exact_fallback_replays=0
        self.dynamic_eager_fallbacks = 0
        self.dynamic_eager_real_rows = 0
        self.dynamic_eager_padding_rows = 0
        self.block_scratch = self.block_scratch_blocks = None
        if self.dynamic_block_graph:
            # Offset zero is the only valid token in each dummy block.
            # Reserve before requests so the allocator never sees these IDs.
            slots=cache.reserve_graph_scratch(DYNAMIC_SCRATCH_BLOCKS*16)
            self.block_scratch=slots[::16].contiguous()
            self.block_scratch_blocks=self.block_scratch//16
        self.block_graph_replays = 0
        self.block_graph_updates = 0
        self.fused_metadata_updates = 0
        self.fused_metadata_extension = None
        if self.fused_metadata:
            from isocline_infer.kernels.fused_graph_metadata import load_extension
            self.fused_metadata_extension = load_extension()
        self.greedy_replays = 0
        self.greedy_rows = 0
        self.cloned_output_bytes = 0
        self.padded_replays = 0
        self.real_rows = 0
        self.padding_rows = 0
        self.fallback_reasons = Counter()
        self.replays_by_key = Counter()
        self.registry_misses = Counter()
        self.profile = os.environ.get("ISOCLINE_INFER_GRAPH_PROFILE", "0") == "1"
        self.timing_ms = Counter()
        self.memory_at_init = self._memory_stats()
        self.capture_memory = {}

    def _memory_stats(self):
        if torch.device(self.device).type != "cuda" or not torch.cuda.is_available():
            return None
        return {name: fn(self.device) / 1024**2 for name, fn in (
            ("allocated_mib", torch.cuda.memory_allocated),
            ("reserved_mib", torch.cuda.memory_reserved),
            ("peak_allocated_mib", torch.cuda.max_memory_allocated),
            ("peak_reserved_mib", torch.cuda.max_memory_reserved),
        )}

    def _fallback(self, reason):
        self.fallbacks += 1
        self.fallback_reasons[reason] += 1
        return None

    def stats(self):
        return {
            "captures": self.captures,
            "greedy_replays": self.greedy_replays,
            "greedy_rows": self.greedy_rows,
            "cloned_output_bytes": self.cloned_output_bytes,
            "metadata_reuse_enabled": self.reuse_metadata,
            "metadata_reuse_updates": self.metadata_reuse_updates,
            "fused_metadata_enabled": self.fused_metadata,
            "fused_metadata_updates": self.fused_metadata_updates,
            "max_context_padding_ratio": (self.max_context_padding_ratio
                if math.isfinite(self.max_context_padding_ratio) else "inf"),
            "context_buckets": list(self.context_buckets),
            "long_graph_max_batch": self.long_graph_max_batch,
            "registry_capacity": self.max_graphs,
            "shared_graph_memory": self.shared_memory,
            "high_concurrency_enabled": self.high_concurrency,
            "block_table_graph_enabled": self.block_table_graph,
            "dynamic_block_graph_enabled": self.dynamic_block_graph,
            "dynamic_eager_fallback_enabled": self.dynamic_eager_fallback,
            "dynamic_eager_fallbacks": self.dynamic_eager_fallbacks,
            "dynamic_eager_real_rows": self.dynamic_eager_real_rows,
            "dynamic_eager_padding_rows": self.dynamic_eager_padding_rows,
            "dynamic_scratch_rows": (0 if self.block_scratch is None else self.block_scratch.numel()),
            "block_table_graph_replays": self.block_graph_replays,
            "block_table_graph_updates": self.block_graph_updates,
            "exact_fallback_capacity": self.exact_fallback.limit,
            "exact_fallback_keys": [self._key_label(key) for key in self.exact_fallback.entries],
            "exact_fallback_replays": self.exact_fallback_replays,
            "registry_size": len(self.entries),
            "fallback_reasons": dict(self.fallback_reasons),
            "replays_by_key": dict(self.replays_by_key),
            "registry_misses_by_key": dict(self.registry_misses),
            "profile_enabled": self.profile,
            "host_timing_ms": dict(self.timing_ms),
            "memory_at_init": self.memory_at_init,
            "memory_current": self._memory_stats(),
            "capture_memory": dict(self.capture_memory),
            "padded_enabled": self.padded,
            "padded_replays": self.padded_replays,
            "real_rows": self.real_rows,
            "padding_rows": self.padding_rows,
            "scratch_slots": self.cache.graph_scratch_slots,
            "scratch_memory_mib": self.cache.graph_scratch_slots * self.cache.bytes_per_token / 1024**2,
            "replays": self.replays,
            "fallbacks": self.fallbacks,
            "capture_ms": self.capture_ms,
            "keys": [self._key_label(key) for key in self.entries],
        }

    @staticmethod
    def _key_label(key):
        return (f"{key[0]}x{key[1]}" + (":greedy" if True in key[2:] else "")
                + (":w8a8" if "w8a8" in key[2:] else "")
                + (":dynamic" if "dynamic" in key[2:] else "")
                + (":block" if "block" in key[2:] else "")
                + (":exact_fallback" if "exact_fallback" in key[2:] else ""))

    def _new_entry(self, batch, slots, valid):
        # All static tensors have stable addresses for the life of the graph.
        static = PackedBatch(
            input_ids=batch.input_ids.clone(),
            positions=batch.positions.clone(),
            write_slots=batch.write_slots.clone(),
            last_indices=batch.last_indices.clone(),
            segments=[],  # Explicit decode metadata bypasses segment iteration.
        )
        entry = GraphEntry(static, slots.clone(), valid.clone())
        if self.reuse_metadata:
            entry.columns = torch.arange(valid.shape[1], device=slots.device, dtype=torch.long)
            entry.row_indices = torch.arange(valid.shape[0], device=slots.device, dtype=torch.long)
        return entry

    def _new_block_entry(self, batch, size=None):
        from isocline_infer.models.block_table_decode import BlockTableDecode
        src = batch.block_decode_metadata
        if size is not None:
            static=PackedBatch(batch.input_ids.new_empty((1,size)),
                batch.positions.new_empty(size),batch.write_slots.new_empty(size),
                torch.arange(size,device=batch.input_ids.device,dtype=torch.long),[])
            meta=BlockTableDecode(src.table.new_empty((size,src.table.shape[1])),
                                  src.lengths.new_empty(size),ragged=True)
            entry=GraphEntry(static,None,None,block_metadata=meta)
            update_dynamic_block_graph_metadata(entry,batch,self.block_scratch,self.block_scratch_blocks)
            return entry
        static = PackedBatch(batch.input_ids.clone(), batch.positions.clone(),
                             batch.write_slots.clone(), batch.last_indices.clone(), [])
        return GraphEntry(static, None, None,
                          block_metadata=BlockTableDecode(src.table.clone(),src.lengths.clone(),ragged=src.ragged))

    def _forward(self, entry):
        block = getattr(entry, "block_metadata", None)
        if block is not None:
            logits = self.model.forward_batch(entry.batch,self.cache,decode_metadata=block)
        elif getattr(entry, "native_w8a8", False):
            from isocline_infer.models.w8a8_decode_adaptive import native_capture
            with native_capture():
                logits = self.model.forward_batch(
                    entry.batch, self.cache, decode_metadata=(entry.slots, entry.valid))
        else:
            logits = self.model.forward_batch(
                entry.batch, self.cache, decode_metadata=(entry.slots, entry.valid))
        return logits.argmax(dim=-1) if entry.greedy else logits

    def _capture(self, entry):
        # Warmup writes only the already reserved, private append slots of this
        # batch. No logical lengths are committed until the executor returns.
        start = time.perf_counter()
        current = torch.cuda.current_stream(self.device)
        if getattr(self, "shared_memory", False):
            # Pool memory is only reused between captures on the same stream.
            if self.capture_stream is None:
                self.capture_stream = torch.cuda.Stream(device=self.device)
                self.capture_pool = torch.cuda.graph_pool_handle()
            stream = self.capture_stream
        else:
            stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._forward(entry)
        current.wait_stream(stream)
        torch.cuda.synchronize(self.device)
        entry.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(entry.graph, stream=stream, pool=getattr(self, "capture_pool", None)):
            entry.logits = self._forward(entry)
        torch.cuda.synchronize(self.device)
        self.capture_ms += (time.perf_counter() - start) * 1000
        self.captures += 1

    @torch.inference_mode()
    def try_forward(self, batch, *, greedy=False, decode_only=False):
        start = time.perf_counter() if self.profile else 0.0
        block = getattr(batch,"block_decode_metadata",None) is not None
        dynamic_block = block and getattr(self,"dynamic_block_graph",False) and batch.block_decode_metadata.ragged
        exact=False
        entries=self.entries
        if block:
            from isocline_infer.models.block_table_decode import block_graph_key
            # A direct batch must not silently switch to gathered attention.
            # Registry misses or incompatible graph settings return direct eager.
            key = block_graph_key(batch,dynamic=dynamic_block) if self.block_table_graph else None
            if key is None:
                aux=getattr(self,"exact_fallback",None)
                # Only recover the exact direct-eager geometry rejected by
                # row padding, never an invalid metadata or gathered path.
                shape=block_graph_key(batch,dynamic=False) if dynamic_block and aux and aux.limit else None
                if shape is None:
                    return self._fallback("block_graph_ineligible")
                candidate=(*shape,True,"block","exact_fallback") if greedy else (*shape,"block","exact_fallback")
                if not aux.admit(candidate):
                    return self._fallback("block_graph_ineligible")
                key=shape
                exact=True
                dynamic_block=False
                entries=aux.entries
        else:
            key, reason = classify_graph(batch, padded=self.padded,
                                         max_context_padding_ratio=self.max_context_padding_ratio,
                                         context_buckets=self.context_buckets,
                                         long_graph_max_batch=self.long_graph_max_batch,
                                         high_concurrency=self.high_concurrency)
            if key is None:
                return self._fallback(reason)
        if greedy:
            key = (*key, True)
        if block:
            key = (*key,"dynamic","block") if dynamic_block else (*key,"block")
        if exact:
            key=(*key,"exact_fallback")
        native = False
        widths = getattr(self.model,"w8a8_decode_graph_widths",None)
        if widths and not block:
            from isocline_infer.models.w8a8_decode_adaptive import native_graph_allowed
            native = native_graph_allowed(key,batch.num_tokens,decode_only,widths)
        if native:
            key = (*key,"w8a8")
        label = self._key_label(key)
        if not exact and key not in entries and len(entries) >= self.max_graphs:
            self.registry_misses[label] += 1
            self._fallback("registry_full")
            if dynamic_block and getattr(self,"dynamic_eager_fallback",False):
                # Keep the admitted bucket's GEMM geometry even when capture
                # capacity is exhausted. No graph or persistent entry is created.
                entry=self._new_block_entry(batch,key[0])
                entry.greedy=greedy
                result=self._forward(entry)[:batch.num_tokens].clone()
                self.dynamic_eager_fallbacks+=1
                self.dynamic_eager_real_rows+=batch.num_tokens
                self.dynamic_eager_padding_rows+=key[0]-batch.num_tokens
                return result
            return None
        real_count = batch.num_tokens
        entry = entries.get(key)
        reused = self.reuse_metadata and entry is not None
        if block:
            if reused:
                if dynamic_block:
                    update_dynamic_block_graph_metadata(entry,batch,self.block_scratch,self.block_scratch_blocks)
                else:
                    update_block_graph_metadata(entry,batch)
                self.block_graph_updates += 1
                self.metadata_reuse_updates += 1
        elif reused:
            fused = update_static_metadata(entry, batch, self.scratch,
                                           fused_extension=self.fused_metadata_extension)
            self.fused_metadata_updates += int(fused)
            self.metadata_reuse_updates += 1
        else:
            batch, slots, valid = prepare_padded_batch(batch, key[0], key[1], self.scratch)
        if self.profile:
            self.timing_ms["metadata"] += (time.perf_counter() - start) * 1000
        if entry is None:
            before = self._memory_stats()
            entry = (self._new_block_entry(batch,key[0] if dynamic_block else None) if block
                     else self._new_entry(batch, slots, valid))
            entry.greedy = greedy
            entry.native_w8a8 = native
            # Capture failures propagate: do not silently continue after a CUDA
            # error. Existing executor rollback and synchronization handle it.
            self._capture(entry)
            entries[key] = entry
            self.capture_memory[label] = {"before": before, "after": self._memory_stats()}
            print(f"DECODE GRAPH CAPTURE | Batch={key[0]} | Width={key[1]} | Greedy={greedy}", flush=True)
        elif not reused:
            copy_start = time.perf_counter() if self.profile else 0.0
            entry.batch.input_ids.copy_(batch.input_ids)
            entry.batch.positions.copy_(batch.positions)
            entry.batch.write_slots.copy_(batch.write_slots)
            entry.batch.last_indices.copy_(batch.last_indices)
            entry.slots.copy_(slots)
            entry.valid.copy_(valid)
            if self.profile:
                self.timing_ms["static_copy"] += (time.perf_counter() - copy_start) * 1000
        replay_start = time.perf_counter() if self.profile else 0.0
        entry.graph.replay()
        if self.profile:
            self.timing_ms["replay_submit"] += (time.perf_counter() - replay_start) * 1000
        self.replays_by_key[label] += 1
        self.replays += 1
        self.block_graph_replays += int(block)
        if exact:
            self.exact_fallback_replays+=1
        self.real_rows += real_count
        self.padding_rows += key[0] - real_count
        self.padded_replays += int(key[0] != real_count)
        # Preserve ownership: later replays cannot overwrite returned outputs.
        clone_start = time.perf_counter() if self.profile else 0.0
        result = entry.logits[:real_count].clone()
        self.cloned_output_bytes += result.numel() * result.element_size()
        if greedy:
            self.greedy_replays += 1
            self.greedy_rows += real_count
        if self.profile:
            self.timing_ms["output_clone_submit"] += (time.perf_counter() - clone_start) * 1000
        return result
