import os
import time

import torch

from isocline_infer.engine.batch import (
    BatchItem,
    BatchSegment,
    PackedBatch
)

from isocline_infer.engine.prefix_executor import (
    PrefixModelExecutor
)


from isocline_infer.engine.batched_graph import BatchedDecodeGraphs
from isocline_infer.engine.overlap import to_device


class BatchedModelExecutor(PrefixModelExecutor):

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.forward_calls = 0

        self.computed_tokens = 0

        self.max_batch_tokens = 0

        self.max_batch_requests = 0

        self.failed = False
        self.decode_graphs = (
            BatchedDecodeGraphs(self.model, self.cache, self.device)
            if os.environ.get("ISOCLINE_INFER_BATCHED_GRAPH", "0") == "1"
            and self.device.type == "cuda"
            else None
        )
        from isocline_infer.engine.cold_prefill_graph import enabled as prefill_graph_enabled, FLAG
        self.cold_prefill_graphs = None
        if prefill_graph_enabled(os.environ.get(FLAG,"0")):
            from isocline_infer.engine.cold_prefill_graph import ColdPrefillGraphs
            self.cold_prefill_graphs = ColdPrefillGraphs(self.model,self.cache,self.device)
        self.graph_greedy = os.environ.get("ISOCLINE_INFER_GRAPH_GREEDY", "0") == "1"
        self.profile = os.environ.get("ISOCLINE_INFER_PROFILE", "0") == "1"
        self.profile_log = self.profile
        from isocline_infer.memory.paged_cache import PagedKVCache
        self.packed_batch_metadata = (
            os.environ.get("ISOCLINE_INFER_PACKED_BATCH_METADATA", "0") == "1"
            and self.device.type == "cuda"
            and type(self.cache) is PagedKVCache
            and self.cache.dtype == torch.float16
        )
        from isocline_infer.engine.packed_metadata import COMPACT_FLAG
        self.compact_decode_metadata = (self.packed_batch_metadata and (
            self.decode_graphs is None or (self.decode_graphs.high_concurrency
                and not self.decode_graphs.fused_metadata))
            and os.environ.get(COMPACT_FLAG,"0")=="1")
        from isocline_infer.models.block_table_decode import FLAG as BLOCK_FLAG, eligible_model
        from isocline_infer.models.attention_precision import fp32_attention_enabled
        self.block_table_decode = (self.compact_decode_metadata
            and (self.decode_graphs is None or self.decode_graphs.block_table_graph)
            and self.cold_prefill_graphs is None and os.environ.get(BLOCK_FLAG,"0")=="1"
            and os.environ.get("ISOCLINE_INFER_VECTORIZED_DECODE","0")=="1"
            and not fp32_attention_enabled() and self.cache.block_size==16
            and torch.cuda.get_device_capability(self.device)==(8,6)
            and eligible_model(self.model,torch))
        from isocline_infer.models.block_table_decode import MIXED_FLAG
        self.mixed_block_decode = (self.block_table_decode
            and os.environ.get(MIXED_FLAG,"0")=="1")
        self.mixed_block_table_builds = 0
        self.mixed_prefill_builds = 0
        self.mixed_prefill_tokens = 0
        self.mixed_block_table_rows = 0
        self.block_table_builds = 0
        self.compact_metadata_builds = 0
        self.packed_metadata_builds = 0
        self.packed_metadata_values = 0

    def memory_stats(self):
        stats = super().memory_stats()
        if self.decode_graphs is not None:
            stats["decode_graphs"] = self.decode_graphs.stats()
        if self.cold_prefill_graphs is not None:
            stats["cold_prefill_graphs"] = self.cold_prefill_graphs.stats()
        if self.packed_batch_metadata:
            stats["packed_batch_metadata"] = dict(
                builds=self.packed_metadata_builds, int64_values=self.packed_metadata_values)
            if self.compact_decode_metadata:
                stats["packed_batch_metadata"]["compact_builds"]=self.compact_metadata_builds
            if self.block_table_decode:
                stats["packed_batch_metadata"]["block_table_builds"]=self.block_table_builds
            if getattr(self,"mixed_block_decode",False):
                stats["packed_batch_metadata"].update(
                    mixed_block_table_builds=self.mixed_block_table_builds,
                    mixed_block_table_rows=self.mixed_block_table_rows,
                    mixed_prefill_builds=self.mixed_prefill_builds,
                    mixed_prefill_tokens=self.mixed_prefill_tokens)
        if os.environ.get("ISOCLINE_INFER_BATCH_PREFILL", "off") != "off":
            from isocline_infer.models.batched_prefill import stats as prefill_stats
            stats["batched_prefill"] = prefill_stats()
        if os.environ.get("ISOCLINE_INFER_EXPERIMENTAL_DECODE", "off") != "off":
            from isocline_infer.models.experimental_decode import stats as experimental_stats
            stats["experimental_decode"] = experimental_stats()
        mode = getattr(self.model, "w8a8_mode", "off")
        if mode != "off":
            from isocline_infer.models.w8a8_model import stats as w8a8_stats, tuned_stats
            stats["w8a8"] = dict(mode=mode,host_calls=w8a8_stats(),tuned_gemm=tuned_stats())
        if getattr(self.model,"w8a8_decode_graph_widths",None):
            from isocline_infer.models.w8a8_decode_model import stats as decode_stats
            stats["w8a8_decode"] = decode_stats(self.model)
        return stats

    def additional_blocks(self, state, count):

        self.cache.validate_state(state)

        target = state.length + count

        if target > self.model.config.max_position_embeddings:
            raise ValueError("Context limit exceeded")

        required = state.required_blocks(target)

        additional = max(
            0,
            required - state.num_blocks
        )

        return (
            additional
            + int(self.prefix.needs_copy_on_write(state))
        )

    def build_batch(self, items):

        if self.packed_batch_metadata:
            from isocline_infer.engine.packed_metadata import build_packed_batch,build_compact_batch
            compact = (build_compact_batch(self.cache,items,self.device,
                         allow_block_table=self.block_table_decode)
                       if self.compact_decode_metadata else None)
            if compact is not None:
                batch,count=compact
                self.compact_metadata_builds+=1
                if batch.block_decode_metadata is not None:
                    self.block_table_builds+=1
            else:
                batch, count = build_packed_batch(self.cache, items, self.device,
                    include_graph_rows=(self.decode_graphs is not None and self.decode_graphs.fused_metadata),
                    allow_mixed_block_table=getattr(self,"mixed_block_decode",False))
                if batch.mixed_block_decode_metadata is not None:
                    self.mixed_block_table_builds+=1
                    self.mixed_block_table_rows+=batch.mixed_block_decode_metadata.table.shape[0]
                if batch.mixed_prefill_metadata is not None:
                    self.mixed_prefill_builds+=1
                    self.mixed_prefill_tokens+=batch.mixed_prefill_metadata.tokens
            self.packed_metadata_builds += 1
            self.packed_metadata_values += count
            return batch

        token_ids = []

        positions = []

        write_slots = []

        last_indices = []

        segments = []

        for item in items:

            state = item.state

            count = len(item.token_ids)

            past_length = state.length

            end_length = past_length + count

            start = len(token_ids)

            end = start + count

            token_ids.extend(item.token_ids)

            positions.extend(
                range(past_length, end_length)
            )

            write_slots.extend(
                state.physical_slot(pos)
                for pos in range(
                    past_length,
                    end_length
                )
            )

            read_slots = self.cache.slot_mapping(
                state,
                0,
                end_length
            )

            last_indices.append(end - 1)

            segments.append(
                BatchSegment(
                    request_id=state.request_id,
                    start=start,
                    end=end,
                    past_length=past_length,
                    read_slots=read_slots
                )
            )

        def tensor(values):

            return torch.tensor(
                values,
                device=self.device,
                dtype=torch.long
            )

        return PackedBatch(

            input_ids=tensor(token_ids).unsqueeze(0),

            positions=tensor(positions),

            write_slots=tensor(write_slots),

            last_indices=tensor(last_indices),

            segments=segments
        )

    def queue_read(self, tokens):
        """Queue the copy of a step's tokens to the CPU; read_tokens() waits."""
        if self.device.type != "cuda":
            return tokens, None
        host = torch.empty(tokens.shape, dtype=tokens.dtype, pin_memory=True)
        host.copy_(tokens, non_blocking=True)
        # Sleep instead of spinning: the next step is already queued, so a
        # slightly late wakeup does not leave the GPU idle.
        event = torch.cuda.Event(blocking=True)
        event.record()
        return host, event

    def read_tokens(self, handle):
        host, event = handle
        if event is not None:
            event.synchronize()
        return host.tolist()

    @torch.inference_mode()
    def execute_batch(self, items, *, greedy=False, feed=None, wait=True):
        """Return one logits row per item, or one token ID per item in greedy mode.

        `feed` is (tokens, rows, positions): input tokens still on the GPU, to
        copy from `tokens[rows]` into the packed batch at `positions`.
        With wait=False the step is only queued; see engine/overlap.py.
        """

        if self.failed:
            raise RuntimeError("Executor is invalidated")

        profile = self.profile
        started = time.perf_counter() if profile else 0.0
        items = list(items)

        if not items:
            raise ValueError("Empty batch")

        seen = set()

        required = 0

        for item in items:

            self.cache.validate_state(item.state)

            request_id = item.state.request_id

            if request_id in seen:
                raise ValueError("Duplicate request")

            seen.add(request_id)

            if not item.token_ids:
                raise ValueError("Empty batch segment")

            if any(
                t < 0 or t >= self.model.config.vocab_size
                for t in item.token_ids
            ):
                raise ValueError("Invalid token ID")

            required += self.additional_blocks(
                item.state,
                len(item.token_ids)
            )

        # Preflight the complete batch before allocation.
        self.prefix.ensure_free(required)

        original_sizes = {
            item.state.request_id: item.state.num_blocks
            for item in items
        }

        preflight_done = time.perf_counter() if profile else 0.0

        try:

            for item in items:

                self._prepare_append(
                    item.state,
                    len(item.token_ids)
                )

                self.cache.reserve(
                    item.state,
                    len(item.token_ids)
                )

            reserve_done = time.perf_counter() if profile else 0.0
            batch = self.build_batch(items)
            if feed is not None:
                source, rows, positions = feed
                index = to_device(rows + positions, self.device)
                batch.input_ids[0].index_copy_(
                    0, index[len(rows):], source.index_select(0, index[:len(rows)])
                )
            build_done = time.perf_counter() if profile else 0.0

            graph_kwargs = {}
            if getattr(self.model, "w8a8_decode_graph_widths", None):
                graph_kwargs["decode_only"] = all(item.is_decode is True for item in items)
            logits = (
                self.decode_graphs.try_forward(batch, greedy=greedy, **graph_kwargs)
                if self.decode_graphs is not None else None
            )
            if logits is None and self.cold_prefill_graphs is not None:
                logits = self.cold_prefill_graphs.try_forward(batch,greedy=greedy)
            if logits is None:
                logits = self.model.forward_batch(batch, self.cache)
                if greedy:
                    logits = logits.argmax(dim=-1)

            forward_done = time.perf_counter() if profile else 0.0

            # Correctness-first synchronization.
            if wait:
                torch.cuda.synchronize(self.device)
            sync_done = time.perf_counter() if profile else 0.0

        except Exception:

            # Do not reclaim blocks if GPU execution
            # itself is in an unrecoverable error state.
            try:
                torch.cuda.synchronize(self.device)
            except Exception:
                self.failed = True
                raise

            for item in items:

                state = item.state

                old_size = original_sizes[
                    state.request_id
                ]

                added = state.block_table[old_size:]

                for block_id in added:

                    self.cache.allocator.release(
                        block_id
                    )

                del state.block_table[old_size:]

            raise

        for item in items:

            self.cache.commit(
                item.state,
                len(item.token_ids)
            )

        self.forward_calls += 1

        self.computed_tokens += batch.num_tokens

        self.max_batch_tokens = max(
            self.max_batch_tokens,
            batch.num_tokens
        )

        self.max_batch_requests = max(
            self.max_batch_requests,
            len(items)
        )

        if profile:
            end = time.perf_counter()
            self.last_profile = {
                "preflight_ms": (preflight_done-started)*1000,
                "reserve_ms": (reserve_done-preflight_done)*1000,
                "metadata_ms": (build_done-reserve_done)*1000,
                "forward_host_ms": (forward_done-build_done)*1000,
                "sync_wait_ms": (sync_done-forward_done)*1000,
                "commit_ms": (end-sync_done)*1000,
                "executor_ms": (end-started)*1000,
                "requests": len(items),
                "tokens": batch.num_tokens,
            }

        if profile and self.profile_log:
            print(
                f"BATCH PROFILE | Requests={len(items)} | Tokens={batch.num_tokens} | "
                f"Preflight={(preflight_done-started)*1000:.2f}ms | "
                f"Reserve={(reserve_done-preflight_done)*1000:.2f}ms | "
                f"Build={(build_done-reserve_done)*1000:.2f}ms | "
                f"ForwardHost={(forward_done-build_done)*1000:.2f}ms | "
                f"SyncWait={(sync_done-forward_done)*1000:.2f}ms | "
                f"CommitAndStats={(end-sync_done)*1000:.2f}ms | "
                f"Total={(end-started)*1000:.2f}ms",
                flush=True
            )

        return logits
