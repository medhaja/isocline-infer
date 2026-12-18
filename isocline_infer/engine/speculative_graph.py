"""Causal query-row expansion for multi-token speculative verification.

Each query sees the same request's committed prefix + proposal prefix through
its own position. Because every layer computes all Q/K/V projections and writes
all KV before attention, these query rows can share the existing vectorized
decode/graph path without exposing a future proposal token. The original
executor still owns allocation, COW, synchronization and commit.
"""
from isocline_infer.engine.batch import BatchSegment
from isocline_infer.engine.batched_graph import classify_graph
from isocline_infer.engine.speculative_executor import SpeculativeExecutor


def expand_causal_query_rows(batch):
    """Expand segments to one query per token, preserving immutable input tensors.

    Mutates only the PackedBatch metadata (new segment list). The indices
    already select every token, set by SpeculativeExecutor.build_batch.
    Preflight checks run before mutation and require an existing prefix.
    """
    cursor=0
    for seg in batch.segments:
        if (seg.start!=cursor or seg.query_length<=0 or seg.past_length<=0 or
                seg.read_slots.ndim!=1 or
                seg.read_slots.numel()!=seg.past_length+seg.query_length):
            raise ValueError("Invalid speculative segment metadata")
        cursor=seg.end
    if cursor!=batch.num_tokens or batch.last_indices.numel()!=batch.num_tokens:
        raise ValueError("Missing speculative query rows")
    rows=[]
    for seg in batch.segments:
        for j in range(seg.query_length):
            i=seg.start+j
            past=seg.past_length+j
            rows.append(BatchSegment(request_id=seg.request_id,start=i,end=i+1,
                                     past_length=past,read_slots=seg.read_slots[:past+1]))
    batch.segments=rows
    return batch


class GraphSpeculativeExecutor(SpeculativeExecutor):
    """Opt-in offline verifier; no changes to normal scheduler or base executor."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.speculative_rounds=0
        self.speculative_graph_replays=0
        self.speculative_graph_fallbacks=0
        self.expanded_rounds=0
        self.unexpanded_rounds=0

    def build_batch(self,items):
        batch=super().build_batch(items)
        if not self._verify_all or all(s.query_length==1 for s in batch.segments):
            return batch
        # Bound expansion to existing graph-capable shapes. For longer contexts
        # or >32 packed rows, preserve M5A grouped-causal eager fallback.
        if (batch.num_tokens>32 or any(s.past_length<=0 or
                s.past_length+s.query_length>512 for s in batch.segments)):
            self.unexpanded_rounds+=1
            return batch
        self.expanded_rounds+=1
        return expand_causal_query_rows(batch)

    def verify_greedy(self,work):
        work=list(work)
        speculative=any(len(ids)>1 for _,ids in work)
        before=self.decode_graphs.replays if self.decode_graphs is not None else 0
        result=super().verify_greedy(work)
        if speculative:
            self.speculative_rounds+=1
            after=self.decode_graphs.replays if self.decode_graphs is not None else before
            if after>before:
                self.speculative_graph_replays+=1
            else:
                self.speculative_graph_fallbacks+=1
        return result

    def speculative_stats(self):
        return dict(speculative_rounds=self.speculative_rounds,
                    speculative_graph_replays=self.speculative_graph_replays,
                    speculative_graph_fallbacks=self.speculative_graph_fallbacks,
                    expanded_rounds=self.expanded_rounds,
                    unexpanded_rounds=self.unexpanded_rounds)
