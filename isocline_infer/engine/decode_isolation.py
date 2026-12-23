"""Bounded, opt-in preference for graph-eligible pure decode."""
from isocline_infer.models.block_table_decode import dynamic_graph_bucket,ragged_bucket

FLAG="ISOCLINE_INFER_EXPERIMENTAL_DECODE_ISOLATION"
MAX_DEFERRALS=2


def isolated_indices(items,registry,block_size,streak,*,greedy):
    """Return the decode indices only if a mixed plan has a usable graph.

    This function never reserves blocks, mutates requests, or captures a
    graph. A full registry without the required key cannot justify deferral.
    """
    if (streak>=MAX_DEFERRALS or not greedy or
            not getattr(registry,"dynamic_block_graph",False)):
        return None
    decode=[i for i,item in enumerate(items) if item.is_decode]
    if not decode or len(decode)==len(items) or any(len(items[i].token_ids)!=1 for i in decode):
        return None
    n=len(decode)
    size=dynamic_graph_bucket(n)
    if size is None:
        return None
    lengths=[items[i].state.length+1 for i in decode]
    width=ragged_bucket(n,lengths,block_size)
    if width is None or size*width>131072:
        return None
    key=(size,width,True,"dynamic","block")
    if key not in registry.entries and len(registry.entries)>=registry.max_graphs:
        return None
    return decode


def next_streak(streak,*,isolated,has_prefill):
    # Reset only after actual prefill progress. Natural all-decode steps
    # must not replenish the number of artificial deferrals.
    if isolated:
        return streak+1
    return 0 if has_prefill else streak
