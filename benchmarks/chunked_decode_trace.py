"""Same-activation comparison at every attention layer.

Observe the experimental result alongside the single-request reference using
exactly the same Q, newly written K/V, physical slots, and mask. Return only
the reference to the rest of the model, so errors cannot accumulate across
layers. This is a diagnostic, never a timing path.
"""
from contextlib import contextmanager
from unittest.mock import patch


def attention_errors(torch,reference,candidate):
    if reference.shape!=candidate.shape or reference.ndim!=4:
        raise ValueError("Mismatched attention shapes")
    a=reference.float().transpose(1,2).reshape(reference.shape[2],-1)
    b=candidate.float().transpose(1,2).reshape(candidate.shape[2],-1)
    err=(a-b).square().mean(-1).sqrt()
    denom=a.square().mean(-1).sqrt().clamp_min(1e-8)
    return dict(max_relative_rmse=float((err/denom).max().item()),
                max_abs_error=float((a-b).abs().max().item()),
                exact_rows=int((a==b).all(-1).sum().item()),
                rows=a.shape[0],finite=bool(torch.isfinite(b).all().item()))


@contextmanager
def trace_attention(torch,rows):
    from isocline_infer.models import attention
    from isocline_infer.models.chunked_decode import DecodeChunks
    from isocline_infer.models.paged_attention import paged_attention_reference
    original=attention.decode_attention

    def traced(q,cache,layer_idx,metadata):
        if not isinstance(metadata,DecodeChunks):
            raise RuntimeError("Trace expected chunked metadata")
        candidate=original(q,cache,layer_idx,metadata)
        outputs=[]
        # Trace operates outside capture. Reconstruct actual histories,
        # including the aligned candidate's masked padding.
        for a,b,slots,valid in metadata.entries:
            lengths=valid.sum(-1).tolist()
            for j,read in enumerate(slots.view(b-a,-1)):
                if not lengths[j] or not bool(valid[j,:lengths[j]].all().item()):
                    raise RuntimeError("Trace expected a nonempty prefix mask")
                i=a+j
                outputs.append(paged_attention_reference(q[:,:,i:i+1,:],cache,layer_idx,read[:lengths[j]]))
        reference=torch.cat(outputs,dim=2)
        result=attention_errors(torch,reference,candidate)
        result.update(layer=int(layer_idx),q_absmax=float(q.abs().max().item()),
                      reference_absmax=float(reference.abs().max().item()),
                      candidate_stride=list(candidate.stride()),reference_stride=list(reference.stride()),
                      chunk_widths=[int(valid.shape[1]) for _,_,_,valid in metadata.entries])
        rows.append(result)
        print("SAME_INPUT_ATTENTION",result,flush=True)
        return reference

    with patch.object(attention,"decode_attention",traced):
        yield
