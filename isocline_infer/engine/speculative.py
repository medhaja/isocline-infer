"""Greedy prompt-lookup speculation, independent of torch and model implementations.

No predicted token is emitted unless the target verifies it. The caller owns
an exclusive, synchronous executor; speculative KV is never published as a
prefix. The final emitted token remains pending (not yet in the cache).
"""
from dataclasses import dataclass, field


def lookup_draft(history, max_draft=4, min_ngram=2, max_ngram=5, window=4096):
    """Find a previous occurrence of the longest suffix and copy its continuation.

    All returned tokens are from existing history; no external draft model.
    Ties prefer the latest occurrence with a full draft, otherwise the longest
    available continuation. No match => ordinary greedy decode.
    """
    if max_draft < 0 or not 1 <= min_ngram <= max_ngram or window < 1:
        raise ValueError("Invalid draft settings")
    if not max_draft:
        return []
    h = history[-window:]
    for n in range(min(max_ngram, len(h)-1), min_ngram-1, -1):
        suffix = h[-n:]
        best = []
        for i in range(len(h)-n-1, -1, -1):
            if h[i:i+n] == suffix:
                candidate = h[i+n:i+n+max_draft]
                if len(candidate) > len(best):
                    best = list(candidate)
                if len(best) == max_draft:
                    break
        if best:
            return best
    return []


@dataclass(frozen=True)
class Verification:
    tokens: tuple[int, ...]
    accepted_draft: int
    keep_inputs: int
    finish_reason: str | None


def select_verified(draft, predictions, remaining, stop_ids=()):
    """predictions[i] predicts the token after input [pending,*draft][i].

    Accept only the matching prefix, then emit the first target correction or
    bonus token. Keep pending + accepted tokens except the final emitted token.
    A stop or output limit truncates immediately, even within accepted draft.
    """
    if remaining < 1 or len(predictions) != len(draft)+1:
        raise ValueError("Invalid verification length")
    stop_ids = set(stop_ids)
    out = []
    accepted = 0
    reason = None
    for i, target in enumerate(predictions):
        target = int(target)
        match = i < len(draft) and target == draft[i]
        out.append(target)
        accepted += int(match)
        if target in stop_ids:
            reason = "stop"
            break
        if len(out) == remaining:
            reason = "length"
            break
        if not match:
            break
    return Verification(tuple(out),accepted,len(out),reason)


def truncate_committed(cache, state, length):
    """Rollback a completed, unpublished append; caller has synchronized CUDA.

    Releases exclusively owned *references* to discarded full pages, leaving
    accepted slots and retained/shared blocks intact. Stale bytes in a retained
    partial page are not visible: length and later writes define validity.
    """
    cache.validate_state(state)
    if type(length) is not int or not 0 <= length <= state.length:
        raise ValueError("Invalid rollback length")
    keep = state.required_blocks(length)
    if keep > state.num_blocks:
        raise RuntimeError("Corrupt block table")
    for block in state.block_table[keep:]:
        cache.allocator.release(block)
    del state.block_table[keep:]
    state.length = length
    # Rolled-back tokens may be replaced; never reuse their block hashes.
    del state.block_hashes[length // state.block_size:]


@dataclass(frozen=True)
class GreedyRequest:
    request_id: str
    prompt_tokens: tuple[int, ...]
    max_new_tokens: int = 32


@dataclass
class SpeculationStats:
    target_prefill_calls: int = 0
    target_decode_calls: int = 0
    target_decode_input_tokens: int = 0
    proposed_tokens: int = 0
    accepted_draft_tokens: int = 0
    verification_requests: int = 0
    fallback_requests: int = 0
    emitted_tokens: int = 0
    rolled_back_tokens: int = 0

    def as_dict(self):
        d = vars(self).copy()
        d["draft_acceptance_rate"] = (self.accepted_draft_tokens/self.proposed_tokens
                                      if self.proposed_tokens else None)
        d["tokens_per_decode_call"] = ((self.emitted_tokens - self._prefill_outputs) / self.target_decode_calls
                                       if self.target_decode_calls else None)
        d.pop("_prefill_outputs",None)
        return d

    _prefill_outputs: int = field(default=0, repr=False)


class SpeculativeGenerator:
    """Standalone offline greedy target runner; no HTTP scheduler changes."""
    def __init__(self,executor,*,max_draft=4,min_ngram=2,max_ngram=5,
                 window=4096,stop_ids=()):
        if not 0<=max_draft<=16 or not 1<=min_ngram<=max_ngram or window<1:
            raise ValueError("Invalid speculation settings")
        self.executor=executor
        self.max_draft=max_draft
        self.min_ngram=min_ngram
        self.max_ngram=max_ngram
        self.window=window
        self.stop_ids=set(stop_ids)

    def generate_many(self,requests):
        requests=list(requests)
        ex=self.executor
        cache=ex.cache
        if not requests:
            raise ValueError("Empty request set")
        if len({r.request_id for r in requests}) != len(requests):
            raise ValueError("Duplicate request ID")
        required=0
        for r in requests:
            if not r.prompt_tokens or type(r.max_new_tokens) is not int or not 1<=r.max_new_tokens:
                raise ValueError("Empty prompt or invalid output limit")
            if any(type(t) is not int or not 0<=t<ex.vocab_size for t in r.prompt_tokens):
                raise ValueError("Invalid prompt token")
            total=len(r.prompt_tokens)+r.max_new_tokens-1
            if total>ex.context_limit:
                raise ValueError("Context limit exceeded")
            required+=(total+cache.block_size-1)//cache.block_size
        if required>cache.allocator.num_free:
            raise RuntimeError("Insufficient blocks for worst-case admitted workload")
        if cache.requests:
            raise RuntimeError("Speculative runner requires an exclusive executor")
        stats=SpeculationStats()
        states={}
        outputs={r.request_id:[] for r in requests}
        reasons={}
        active=list(requests)
        try:
            for r in requests:
                states[r.request_id]=ex.create_request(r.request_id)
            # Only last prefill position is projected, as in normal serving.
            rows=ex.prefill_greedy([(states[r.request_id],list(r.prompt_tokens)) for r in active])
            stats.target_prefill_calls+=1
            if len(rows)!=len(active):raise RuntimeError("Unexpected prefill results")
            for r,t in zip(active,rows):
                t=int(t)
                outputs[r.request_id].append(t)
                stats.emitted_tokens+=1;stats._prefill_outputs+=1
                if t in self.stop_ids:reasons[r.request_id]="stop"
                elif r.max_new_tokens==1:reasons[r.request_id]="length"
            for r in active:
                if r.request_id in reasons:ex.release_request(states[r.request_id])
            active=[r for r in active if r.request_id not in reasons]

            while active:
                work=[];drafts=[];starts=[]
                for r in active:
                    state=states[r.request_id];out=outputs[r.request_id]
                    if state.length!=len(r.prompt_tokens)+len(out)-1:
                        raise RuntimeError("Pending-token invariant violated")
                    remaining=r.max_new_tokens-len(out)
                    draft=lookup_draft(list(r.prompt_tokens)+out,
                                       min(self.max_draft,remaining-1),
                                       self.min_ngram,self.max_ngram,self.window)
                    if draft:
                        stats.verification_requests+=1
                    else:
                        stats.fallback_requests+=1
                    stats.proposed_tokens+=len(draft)
                    drafts.append(draft);starts.append(state.length)
                    work.append((state,[out[-1],*draft]))
                predictions=ex.verify_greedy(work)
                stats.target_decode_calls+=1
                stats.target_decode_input_tokens+=sum(len(tokens) for _,tokens in work)
                if len(predictions)!=len(active):raise RuntimeError("Unexpected verifier result")
                for r,draft,start,pred in zip(active,drafts,starts,predictions):
                    state=states[r.request_id];out=outputs[r.request_id]
                    if state.length!=start+1+len(draft):
                        raise RuntimeError("Verifier commit invariant violated")
                    selected=select_verified(draft,pred,r.max_new_tokens-len(out),self.stop_ids)
                    target_len=start+selected.keep_inputs
                    stats.rolled_back_tokens+=state.length-target_len
                    ex.truncate_after_verify(state,target_len)
                    out.extend(selected.tokens)
                    stats.emitted_tokens+=len(selected.tokens)
                    stats.accepted_draft_tokens+=selected.accepted_draft
                    if state.length!=len(r.prompt_tokens)+len(out)-1:
                        raise RuntimeError("Rollback invariant violated")
                    if selected.finish_reason is not None:
                        reasons[r.request_id]=selected.finish_reason
                        ex.release_request(state)
                active=[r for r in active if r.request_id not in reasons]
        finally:
            # GPU fatal errors invalidate the executor; do not reuse its cache.
            for state in states.values():
                if not state.closed and not getattr(ex,"failed",False):
                    ex.release_request(state)
        return {r.request_id:{"token_ids":outputs[r.request_id],
                              "finish_reason":reasons[r.request_id]} for r in requests},stats.as_dict()
