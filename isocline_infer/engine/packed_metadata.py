"""Opt-in dense KV batch metadata construction with one device tensor.

Plan physical slots on the host, then create contiguous non-overlapping
views into a single int64 tensor. No changes to allocator or graph ownership.
"""


def plan_metadata(cache, items):
    tokens, positions, writes, last, reads, segments = [], [], [], [], [], []
    for item in items:
        state = item.state
        cache.validate_state(state)
        count = len(item.token_ids)
        past = state.length
        end = past + count
        bs = state.block_size
        if count <= 0 or past < 0 or bs <= 0 or bs != cache.block_size or end > state.allocated_slots:
            raise ValueError("Invalid packed slot mapping range")
        # Walk the actual allocated physical block table, including fragmented
        # tables, shared prefix blocks and the just-reserved append blocks.
        nblocks = (end+bs-1)//bs
        slots = []
        for i, block in enumerate(state.block_table[:nblocks]):
            base = block*bs
            slots.extend(range(base,base+min(bs,end-i*bs)))
        start = len(tokens)
        tokens.extend(item.token_ids)
        positions.extend(range(past,end))
        writes.extend(slots[past:end])
        last.append(start+count-1)
        segments.append((state.request_id,start,start+count,past,len(reads),end))
        reads.extend(slots)
    return tokens, positions, writes, last, reads, segments


def build_packed_batch(cache, items, device, *, include_graph_rows=False):
    import torch
    from isocline_infer.engine.batch import BatchSegment, PackedBatch
    tokens, positions, writes, last, reads, specs = plan_metadata(cache,items)
    n, count = len(tokens),len(last)
    graph_rows = (include_graph_rows and n == count and n > 0 and
                  all(end-start == 1 and past > 0 for _,start,end,past,_,_ in specs))
    descriptors = ([spec[-2] for spec in specs]+[spec[-1] for spec in specs]) if graph_rows else []
    flat = torch.tensor(tokens+positions+writes+last+reads+descriptors,device=device,dtype=torch.long)
    read_base = 3*n+count
    segments = [BatchSegment(request_id=request_id,start=start,end=end,
                              past_length=past,read_slots=flat.narrow(0,read_base+off,length))
                for request_id,start,end,past,off,length in specs]
    batch = PackedBatch(input_ids=flat.narrow(0,0,n).unsqueeze(0),
                        positions=flat.narrow(0,n,n),
                        write_slots=flat.narrow(0,2*n,n),
                        last_indices=flat.narrow(0,3*n,count),segments=segments,
                        packed_graph_metadata=flat if graph_rows else None)
    return batch, flat.numel()
