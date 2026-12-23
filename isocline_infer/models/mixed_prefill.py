"""Opt-in direct block-table prefill for the trusted mixed FP16 scheduler path."""
from dataclasses import dataclass
import os

FLAG="ISOCLINE_INFER_EXPERIMENTAL_MIXED_PREFILL"
EXTENDED_FLAG="ISOCLINE_INFER_EXPERIMENTAL_EXTENDED_PREFILL"
TILE=16
BUCKETS=(64,128,256,512)


@dataclass(frozen=True)
class MixedPrefill:
    table: object
    descriptors: object  # [relative packed start, past length, query length]
    tiles: object        # [request index, local query tile start]
    tokens: int


def plan(cache,items,prefix):
    extended=os.environ.get(EXTENDED_FLAG,"0")=="1"
    if (os.environ.get(FLAG,"0")!="1" or cache.block_size!=16
            or not (0 if extended else 1)<=prefix<len(items)
            or os.environ.get("ISOCLINE_INFER_BATCH_PREFILL","off")!="off"
            or os.environ.get("ISOCLINE_INFER_PREFILL_ATTENTION","reference")!="reference"):
        return None
    if any(getattr(i,"is_decode",False) is not True or len(i.token_ids)!=1
           or i.state.length<=0 for i in items[:prefix]):
        return None
    suffix=items[prefix:]
    lengths=[len(i.token_ids) for i in suffix]
    ends=[i.state.length+n for i,n in zip(suffix,lengths)]
    if (any(getattr(i,"is_decode",False) is True for i in suffix)
            or not any(n>1 for n in lengths)
            or any(not 1<=n<=(512 if extended else 128) for n in lengths)
            or min(ends)<1 or max(ends)>512 or sum(lengths)>(4096 if extended else 2048)):
        return None
    width=next(w for w in BUCKETS if w>=max(ends))
    nb=width//16
    tables=[];descriptors=[];tiles=[];start=0
    for rid,(item,n,end) in enumerate(zip(suffix,lengths,ends)):
        s=item.state
        cache.validate_state(s)
        needed=(end+15)//16
        if s.length<0 or s.block_size!=16 or end>s.allocated_slots:
            raise ValueError("Invalid prefill allocation")
        blocks=s.block_table[:needed]
        if len(blocks)!=needed:
            raise ValueError("Incomplete prefill block table")
        tables.extend(blocks+[-1]*(nb-needed))
        descriptors.extend((start,s.length,n))
        for local in range(0,n,TILE):
            tiles.extend((rid,local))
        start+=n
    return tables,descriptors,tiles,len(suffix),nb,start


def leading_decode(items):
    """Only the scheduler's explicit decode bit can define the prefix."""
    n=0
    while n<len(items) and getattr(items[n],"is_decode",False) is True:
        n+=1
    return n


def from_flat(flat,offset,planned):
    table,desc,tiles,n,nb,tokens=planned
    t=flat.narrow(0,offset,len(table)).view(n,nb)
    d=flat.narrow(0,offset+len(table),len(desc)).view(n,3)
    r=flat.narrow(0,offset+len(table)+len(desc),len(tiles)).view(-1,2)
    return MixedPrefill(t,d,r,tokens)
