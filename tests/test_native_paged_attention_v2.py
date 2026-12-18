import math
import pytest
import torch
from isocline_infer.kernels.native_paged_attention_v2 import load_extension
from isocline_infer.models.paged_attention import vectorized_decode_attention

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

class CacheView:
    """One physical layer with the exact PagedKVCache.gather layout."""
    def __init__(self, k, v):
        self.k, self.v = k, v

    def gather(self, layer_idx, slots):
        assert layer_idx == 0
        return tuple(t.flatten(0, 1).index_select(0, slots).transpose(0, 1).unsqueeze(0)
                     for t in (self.k, self.v))


def make_case(rows, width, hq=14, hkv=2):
    # 1024 ordinary blocks + 2 scratch blocks; physical indices may exceed 16383.
    k = torch.randn(1026, 16, hkv, 64, device="cuda", dtype=torch.float16)
    v = torch.randn_like(k)
    # Same non-contiguous layout as attention.forward_batch before RoPE.
    q = torch.randn(1, rows, hq, 64, device="cuda", dtype=torch.float16).transpose(1, 2)
    slots = torch.randint(0, 1026*16, (rows, width), device="cuda")
    lengths = torch.randint(1, width+1, (rows,), device="cuda")
    lengths[0] = width
    valid = torch.arange(width, device="cuda")[None, :] < lengths[:, None]
    slots = torch.where(valid, slots, slots[:, :1]).flatten().contiguous()
    return q, k, v, slots, valid.contiguous()


def reference_fp32(q, k, v, slots, valid):
    r, w = valid.shape
    hq, hkv = q.shape[1], k.shape[2]
    safe = torch.where(valid.flatten(), slots, 0)
    kk = k.flatten(0, 1).index_select(0, safe).reshape(r,w,hkv,64).permute(0,2,1,3).float()
    vv = v.flatten(0, 1).index_select(0, safe).reshape(r,w,hkv,64).permute(0,2,1,3).float()
    qq = q[0].transpose(0,1).reshape(r,hkv,hq//hkv,64).float()
    scores = torch.einsum('rhgd,rhwd->rhgw', qq, kk) / math.sqrt(64)
    scores = scores.masked_fill(~valid[:,None,None,:], float('-inf'))
    p = torch.softmax(scores, dim=-1).nan_to_num(nan=0.)
    out = torch.einsum('rhgw,rhwd->rhgd',p,vv)
    return out.reshape(r,hq,64).transpose(0,1).unsqueeze(0).half()

@pytest.fixture(scope='module')
def kernel():
    return load_extension()

@pytest.mark.parametrize('rows', [1, 4, 16, 32])
@pytest.mark.parametrize('width', [1, 17, 63, 64, 65, 129, 256, 512, 1024, 2048])
@torch.inference_mode()
def test_parity(kernel, rows, width):
    q,k,v,s,m = make_case(rows,width)
    result = kernel.forward(q,k,v,s,m)
    expected = reference_fp32(q,k,v,s,m)
    legacy = vectorized_decode_attention(q,CacheView(k,v),0,(s,m))
    torch.testing.assert_close(result,expected,atol=2e-3,rtol=2e-3)
    torch.testing.assert_close(result,legacy,atol=5e-3,rtol=5e-3)
    assert result.shape == q.shape
    assert result.transpose(1,2).is_contiguous()

@pytest.mark.parametrize('hq,hkv', [(4,4),(8,2),(14,2)])
@torch.inference_mode()
def test_mask_and_scratch(kernel,hq,hkv):
    q,k,v,s,m=make_case(4,17,hq,hkv)
    m[1].fill_(False)  # Defined native behavior: all-masked row returns zero.
    s[~m.flatten()] = -1
    s[0]=1026*16-1
    result=kernel.forward(q,k,v,s,m)
    torch.testing.assert_close(result,reference_fp32(q,k,v,s,m),atol=2e-3,rtol=2e-3)
    assert torch.count_nonzero(result[:,:,1,:]).item()==0

@torch.inference_mode()
def test_dynamic_graph(kernel):
    q,k,v,s,m=make_case(8,257)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3): kernel.forward(q,k,v,s,m)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): out=kernel.forward(q,k,v,s,m)
    for _ in range(5):
        q.copy_(torch.randn_like(q))
        k.copy_(torch.randn_like(k))
        v.copy_(torch.randn_like(v))
        s.random_(0,1026*16)
        m.copy_(torch.rand(m.shape,device='cuda')>0.5)
        m[:,0]=True
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out,reference_fp32(q,k,v,s,m),atol=2e-3,rtol=2e-3)

@torch.inference_mode()
def test_invalid_inputs(kernel):
    q,k,v,s,m=make_case(2,17)
    for args in [(q.float(),k,v,s,m),(q,k,v,s.int(),m),(q,k,v,s,m.float()),(q,k,v,s[:-1],m),(q[:,:,:,:32],k,v,s,m)]:
        with pytest.raises(RuntimeError): kernel.forward(*args)


@torch.inference_mode()
def test_empty_partitions_and_invalid_padding(kernel):
    q,k,v,s,m=make_case(4,257)
    m.zero_()
    m[0,0]=True
    m[1,64]=True
    m[3,256]=True
    s[~m.flatten()]=-1
    out=kernel.forward(q,k,v,s,m)
    torch.testing.assert_close(out,reference_fp32(q,k,v,s,m),atol=2e-3,rtol=2e-3)
    assert torch.count_nonzero(out[:,:,2,:]).item()==0

@torch.inference_mode()
def test_single_valid_token_in_last_partition(kernel):
    q,k,v,s,m=make_case(1,129)
    m.zero_(); m[0,-1]=True
    s[~m.flatten()]=-1
    out=kernel.forward(q,k,v,s,m)
    torch.testing.assert_close(out,reference_fp32(q,k,v,s,m),atol=2e-3,rtol=2e-3)
