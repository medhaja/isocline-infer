"""Opt-in dense KV batch metadata construction with one device tensor.

Plan physical slots on the host, then create contiguous non-overlapping
views into a single int64 tensor. No changes to allocator or graph ownership.
"""
from isocline_infer.engine.overlap import to_device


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


def plan_mixed_direct(cache,items):
    """Trusted leading decode prefix; only genuine multi-token mixed work."""
    from isocline_infer.models.block_table_decode import MIXED_FLAG
    import os
    if os.environ.get(MIXED_FLAG,"0")!="1":
        return None
    n=0
    while n<len(items) and getattr(items[n],"is_decode",False) is True:
        n+=1
    if (not n or n==len(items)
            or any(getattr(i,"is_decode",False) for i in items[n:])
            or not any(len(i.token_ids)>1 for i in items[n:])):
        return None
    # The ordinary ragged planner validates block geometry/ownership,
    # per-row append bounds, true decode semantics and padding limits.
    plan=plan_ragged_direct(cache,items[:n],coverage=False)
    if plan is None:
        return None
    _,_,_,_,table,nb,_,lengths=plan
    return n,table,nb,lengths


def build_packed_batch(cache, items, device, *, include_graph_rows=False,
                       allow_mixed_block_table=False):
    from isocline_infer.engine.batch import BatchSegment, PackedBatch
    tokens, positions, writes, last, reads, specs = plan_metadata(cache,items)
    n, count = len(tokens),len(last)
    graph_rows = (include_graph_rows and n == count and n > 0 and
                  all(end-start == 1 and past > 0 for _,start,end,past,_,_ in specs))
    descriptors = ([spec[-2] for spec in specs]+[spec[-1] for spec in specs]) if graph_rows else []
    mixed=plan_mixed_direct(cache,items) if allow_mixed_block_table else None
    extra=(mixed[1]+mixed[3]) if mixed is not None else []
    prefill=None
    if allow_mixed_block_table:
        import os
        from isocline_infer.models.mixed_prefill import plan,leading_decode,EXTENDED_FLAG
        if mixed is not None:
            prefill=plan(cache,items,mixed[0])
        elif os.environ.get(EXTENDED_FLAG,"0")=="1":
            prefill=plan(cache,items,leading_decode(items))
    prefill_extra=(prefill[0]+prefill[1]+prefill[2]) if prefill is not None else []
    flat = to_device(tokens+positions+writes+last+reads+descriptors+extra+prefill_extra,device)
    read_base = 3*n+count
    segments = [BatchSegment(request_id=request_id,start=start,end=end,
                              past_length=past,read_slots=flat.narrow(0,read_base+off,length))
                for request_id,start,end,past,off,length in specs]
    batch = PackedBatch(input_ids=flat.narrow(0,0,n).unsqueeze(0),
                        positions=flat.narrow(0,n,n),
                        write_slots=flat.narrow(0,2*n,n),
                        last_indices=flat.narrow(0,3*n,count),segments=segments,
                        packed_graph_metadata=flat if graph_rows else None)
    if mixed is not None:
        from isocline_infer.models.block_table_decode import BlockTableDecode
        rows,_,nb,_=mixed
        base=read_base+len(reads)+len(descriptors)
        table=flat.narrow(0,base,rows*nb).view(rows,nb)
        lengths=flat.narrow(0,base+rows*nb,rows)
        batch.mixed_block_decode_metadata=BlockTableDecode(table,lengths,ragged=True)
    if prefill is not None:
        from isocline_infer.models.mixed_prefill import from_flat
        batch.mixed_prefill_metadata=from_flat(flat,read_base+len(reads)+len(descriptors)+len(extra),prefill)
    return batch, flat.numel()


COMPACT_FLAG = "ISOCLINE_INFER_COMPACT_DECODE_METADATA"


def plan_compact(cache, items, *, allow_block_table=False):
    """Uniform eager decode only: transfer blocks instead of physical tokens."""
    n = len(items)
    if n <= 32 or any(getattr(item,"is_decode",False) is not True
                      or len(item.token_ids)!=1 for item in items):
        return None
    past = items[0].state.length
    width = past+1
    from isocline_infer.models.block_table_decode import supported_geometry
    bs = cache.block_size
    direct = allow_block_table and supported_geometry(n, width, bs)
    if (past <= 0 or (n*width > 65536 and not direct)
            or any(item.state.length!=past for item in items)):
        return None
    if bs <= 0:
        raise ValueError("Invalid block size")
    blocks = (width+bs-1)//bs
    tokens, positions, writes, tables = [], [], [], []
    for item in items:
        state=item.state
        cache.validate_state(state)
        if state.block_size!=bs or width>state.allocated_slots:
            raise ValueError("Invalid compact slot mapping range")
        table=state.block_table[:blocks]
        tokens.append(item.token_ids[0])
        positions.append(past)
        writes.append(state.physical_slot(past))
        tables.extend(table)
    return tokens,positions,writes,list(range(n)),tables,blocks,width


def plan_ragged_direct(cache,items,*,coverage=True):
    """Trusted variable-length pure decode; pad block IDs with -1 only."""
    from isocline_infer.models.block_table_decode import any_lengths,ragged_bucket
    n=len(items)
    # The last token of a prompt read in chunks is computed exactly like a
    # decode token: one query over that request's own history.
    tail=any_lengths()
    if any(len(item.token_ids)!=1 or not (getattr(item,"is_decode",False) is True
           or tail and item.state.length>0) for item in items):
        return None
    lengths=[item.state.length+1 for item in items]
    width=ragged_bucket(n,lengths,cache.block_size,coverage=coverage)
    if width is None:
        return None
    nb=width//16
    tokens,positions,writes,tables=[],[],[],[]
    for item,length in zip(items,lengths):
        state=item.state
        cache.validate_state(state)
        if state.block_size!=16 or length>state.allocated_slots:
            raise ValueError("Invalid ragged slot mapping range")
        blocks=(length+15)//16
        table=state.block_table[:blocks]
        if len(table)!=blocks:
            raise ValueError("Incomplete ragged block table")
        tokens.append(item.token_ids[0])
        positions.append(length-1)
        writes.append(state.physical_slot(length-1))
        tables.extend(table)
        tables.extend([-1]*(nb-blocks))
    return tokens,positions,writes,list(range(n)),tables,nb,width,lengths


def build_ragged_direct(cache,items,device):
    import torch
    from isocline_infer.engine.batch import BatchSegment,PackedBatch
    from isocline_infer.models.block_table_decode import BlockTableDecode
    plan=plan_ragged_direct(cache,items)
    if plan is None:
        return None
    tokens,positions,writes,last,tables,nb,width,lengths=plan
    n=len(items)
    flat=to_device(tokens+positions+writes+last+tables,device)
    table=flat[4*n:].view(n,nb)
    # Only actual valid physical slots escape in segment views; sentinel
    # padded slots exist solely in masked block-table metadata.
    slots=(table[:,:,None]*16+torch.arange(16,device=device,dtype=torch.long)).view(n,width)
    segments=[BatchSegment(item.state.request_id,i,i+1,lengths[i]-1,slots[i,:lengths[i]])
              for i,item in enumerate(items)]
    meta=BlockTableDecode(table,flat[n:2*n]+1,ragged=True)
    batch=PackedBatch(flat[:n].unsqueeze(0),flat[n:2*n],flat[2*n:3*n],
                      flat[3*n:4*n],segments,block_decode_metadata=meta)
    return batch,flat.numel()


def build_compact_batch(cache, items, device, *, allow_block_table=False):
    import torch
    from isocline_infer.engine.batch import BatchSegment,PackedBatch
    from isocline_infer.models.block_table_decode import BlockTableDecode, supported_geometry
    if allow_block_table:
        from isocline_infer.models.block_table_decode import RAGGED_FLAG
        import os
        if os.environ.get(RAGGED_FLAG,"0")=="1":
            result=build_ragged_direct(cache,items,device)
            if result is not None:
                return result
    plan=plan_compact(cache,items,allow_block_table=allow_block_table)
    if plan is None:
        return None
    tokens,positions,writes,last,tables,nblocks,width=plan
    n=len(items)
    bs=cache.block_size
    flat=to_device(tokens+positions+writes+last+tables,device)
    table=flat[4*n:].view(n,nblocks)
    # Physical block ownership/COW has already been resolved by the allocator.
    # The last incomplete block is sliced before any KV index is dereferenced.
    slots=(table[:,:,None]*bs+torch.arange(bs,device=device,dtype=torch.long)).view(n,-1)
    slots=slots[:,:width].contiguous()
    segments=[BatchSegment(item.state.request_id,i,i+1,width-1,slots[i])
              for i,item in enumerate(items)]
    direct = (BlockTableDecode(table,flat[n:2*n]+1) if allow_block_table
              and supported_geometry(n,width,bs) else None)
    batch=PackedBatch(flat[:n].unsqueeze(0),flat[n:2*n],flat[2*n:3*n],
                      flat[3*n:4*n],segments,dense_decode_slots=slots,
                      block_decode_metadata=direct)
    return batch,flat.numel()
