"""Target adapter for Isocline Infer's real packed paged executor.

A multi-token segment already has causal attention. Selecting all hidden
positions via PackedBatch.last_indices gives one prediction per input token,
without changing the model or normal scheduler. Existing graph classification
falls back for multi-token segments, and handles ordinary one-token rows.
"""
import torch
from isocline_infer.engine.batch import BatchItem
from isocline_infer.engine.batch_executor import BatchedModelExecutor
from isocline_infer.engine.speculative import truncate_committed


class SpeculativeExecutor(BatchedModelExecutor):
    def __init__(self,*args,**kwargs):
        self._verify_all=False
        super().__init__(*args,**kwargs)

    @property
    def context_limit(self):
        return self.model.config.max_position_embeddings

    @property
    def vocab_size(self):
        return self.model.config.vocab_size

    def build_batch(self,items):
        batch=super().build_batch(items)
        if self._verify_all:
            batch.last_indices=torch.arange(batch.num_tokens,device=self.device,dtype=torch.long)
        return batch

    @torch.inference_mode()
    def prefill_greedy(self,work):
        if self._verify_all:raise RuntimeError("Reentrant verification")
        work=list(work)
        if any(s.length!=0 for s,_ in work):raise ValueError("Expected fresh state")
        tokens=self.execute_batch([BatchItem(s,ids) for s,ids in work],greedy=True)
        return tokens.tolist()

    @torch.inference_mode()
    def verify_greedy(self,work):
        work=list(work)
        if self._verify_all:raise RuntimeError("Reentrant verification")
        if any(not s.length or not 1<=len(ids)<=17 for s,ids in work):
            raise ValueError("Verification requires prefetched state and 1..17 input tokens")
        self._verify_all=True
        try:
            # execute_batch synchronizes before committing lengths and returns
            # one GPU argmax per selected packed position.
            result=self.execute_batch([BatchItem(s,ids) for s,ids in work],greedy=True).tolist()
        finally:
            self._verify_all=False
        if len(result)!=sum(len(ids) for _,ids in work):
            raise RuntimeError("Incorrect verifier result shape")
        rows=[];i=0
        for _,ids in work:
            rows.append(result[i:i+len(ids)])
            i+=len(ids)
        return rows

    def truncate_after_verify(self,state,length):
        if self.failed or self._verify_all:
            raise RuntimeError("Unsafe verification rollback")
        # execute_batch synchronizes the device before committing the append.
        truncate_committed(self.cache,state,length)
