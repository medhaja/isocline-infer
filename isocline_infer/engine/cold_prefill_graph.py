"""Bounded cold-prefill CUDA Graph experiment.

Exact 128-token initial chunks, C1/C4, dense FP16 paged cache only. No
padding, history or speculative/mixed chunks. Allocation, scheduler state,
logical KV commit and synchronization remain owned by BatchedModelExecutor.
"""
import time
from collections import Counter
from types import SimpleNamespace

FLAG="ISOCLINE_INFER_COLD_PREFILL_GRAPH"
WIDTH=128
BATCHES=(1,4)
MAX_GRAPHS=2


def enabled(value):
    if value not in ("0","1"):
        raise ValueError(f"{FLAG} must be 0 or 1")
    return value=="1"


def cold_key(batch,greedy=False):
    count=len(batch.segments)
    if count not in BATCHES or batch.num_tokens!=count*WIDTH:
        return None
    for i,s in enumerate(batch.segments):
        if (s.past_length!=0 or s.start!=i*WIDTH or s.end!=(i+1)*WIDTH
                or s.read_slots.numel()!=WIDTH):
            return None
    return count,WIDTH,bool(greedy)


def label(key):
    return f"{key[0]}x{key[1]}"+(":greedy" if key[2] else ":logits")


class ColdPrefillGraphs:
    def __init__(self,model,cache,device):
        import torch
        from isocline_infer.memory.paged_cache import PagedKVCache
        cfg=model.config
        if (torch.device(device).type!="cuda" or torch.cuda.get_device_capability(device)!=(8,6)
                or type(cache) is not PagedKVCache or cache.dtype!=torch.float16
                or model.training or getattr(model,"w8a8_mode","off")!="smooth_combined"
                or (cfg.hidden_size,cfg.intermediate_size,cfg.num_hidden_layers,cfg.vocab_size)!=(896,4864,24,151936)):
            raise ValueError("Cold prefill graphs require measured SM86 Qwen W8A8 geometry")
        self.model=model
        self.cache=cache
        self.device=device
        self.entries={}
        self.captures=0
        self.replays=0
        self.rows=0
        self.capture_ms=0.
        self.replays_by_key=Counter()
        self.registry_misses=Counter()
        self.capture_memory={}

    def _memory(self):
        import torch
        return dict(allocated_mib=torch.cuda.memory_allocated(self.device)/2**20,
                    reserved_mib=torch.cuda.memory_reserved(self.device)/2**20)

    def stats(self):
        return dict(captures=self.captures,replays=self.replays,rows=self.rows,capture_ms=self.capture_ms,
                    capacity=MAX_GRAPHS,registry_size=len(self.entries),
                    replays_by_key=dict(self.replays_by_key),registry_misses=dict(self.registry_misses),
                    capture_memory=dict(self.capture_memory),memory_current=self._memory())

    @staticmethod
    def _static(batch):
        from isocline_infer.engine.batch import BatchSegment,PackedBatch
        return PackedBatch(input_ids=batch.input_ids.clone(),positions=batch.positions.clone(),
                    write_slots=batch.write_slots.clone(),last_indices=batch.last_indices.clone(),
                    segments=[BatchSegment(s.request_id,s.start,s.end,s.past_length,s.read_slots.clone())
                              for s in batch.segments])

    @staticmethod
    def _refresh(static,batch):
        for key in ("input_ids","positions","write_slots","last_indices"):
            getattr(static,key).copy_(getattr(batch,key))
        for dst,src in zip(static.segments,batch.segments):
            dst.read_slots.copy_(src.read_slots)

    def _forward(self,batch,greedy):
        out=self.model.forward_batch(batch,self.cache)
        return out.argmax(dim=-1) if greedy else out

    def _capture(self,batch,greedy,key):
        import torch
        start=time.perf_counter()
        static=self._static(batch)
        before=self._memory()
        stream=torch.cuda.Stream(device=self.device)
        current=torch.cuda.current_stream(self.device)
        stream.wait_stream(current)
        # Only the already-reserved private cold slots are written. The
        # executor commits once, after capture/replay returns and synchronizes.
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._forward(static,greedy)
        current.wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            output=self._forward(static,greedy)
        torch.cuda.synchronize(self.device)
        self.captures+=1
        ms=(time.perf_counter()-start)*1000
        self.capture_ms+=ms
        self.capture_memory[label(key)]=dict(before=before,after=self._memory(),capture_ms=ms)
        print(f"COLD PREFILL GRAPH CAPTURE | {label(key)} | {ms:.2f}ms",flush=True)
        return SimpleNamespace(batch=static,graph=graph,output=output)

    def try_forward(self,batch,*,greedy=False):
        key=cold_key(batch,greedy)
        if key is None:
            return None
        entry=self.entries.get(key)
        if entry is None:
            if len(self.entries)>=MAX_GRAPHS:
                self.registry_misses[label(key)]+=1
                return None
            # Do not swallow a capture failure and continue with a poisoned
            # context; use the executor's synchronization/rollback contract.
            entry=self._capture(batch,greedy,key)
            self.entries[key]=entry
        else:
            self._refresh(entry.batch,batch)
        entry.graph.replay()
        self.replays+=1
        self.rows+=batch.num_tokens
        self.replays_by_key[label(key)]+=1
        # Caller owns the result across subsequent graph replays.
        return entry.output.clone()
