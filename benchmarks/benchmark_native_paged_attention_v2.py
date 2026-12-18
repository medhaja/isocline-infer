"""Graph benchmark against the current Isocline Infer vectorized decode implementation."""
import statistics
import torch
from isocline_infer.models.paged_attention import vectorized_decode_attention
from isocline_infer.kernels.native_paged_attention import load_extension as load_v1
from isocline_infer.kernels.native_paged_attention_v2 import load_extension as load_v2

OPS=8
REPLAYS=100
REPEATS=5

class CacheView:
    def __init__(self,k,v): self.k,self.v=k,v
    def gather(self,layer_idx,slots):
        return tuple(t.flatten(0,1).index_select(0,slots).transpose(0,1).unsqueeze(0) for t in (self.k,self.v))

def capture(fn):
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5): fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(OPS): out=fn()
    return g,out

def measure(g):
    for _ in range(10): g.replay()
    torch.cuda.synchronize()
    a=torch.cuda.Event(enable_timing=True); b=torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(REPLAYS): g.replay()
    b.record(); b.synchronize()
    return a.elapsed_time(b)*1000/(OPS*REPLAYS)

@torch.inference_mode()
def run(v1,v2,rows,width):
    k=torch.randn(1026,16,2,64,device='cuda',dtype=torch.float16)
    v=torch.randn_like(k)
    q=torch.randn(1,rows,14,64,device='cuda',dtype=torch.float16).transpose(1,2)
    # Random physical block order, contiguous logical positions within each block.
    # Shared blocks between requests are permitted (prefix cache).
    block_ids=torch.randint(0,1026,(rows,(width+15)//16),device='cuda')
    s=(block_ids[:,:,None]*16+torch.arange(16,device='cuda')).reshape(rows,-1)[:,:width]
    lengths=torch.randint(max(1,width//2),width+1,(rows,),device='cuda'); lengths[0]=width
    m=(torch.arange(width,device='cuda')[None,:]<lengths[:,None]).contiguous()
    s=torch.where(m,s,s[:,:1]).flatten().contiguous()
    cache=CacheView(k,v)
    base,expected=capture(lambda: vectorized_decode_attention(q,cache,0,(s,m)))
    g1,out1=capture(lambda: v1.forward(q,k,v,s,m))
    g2,out2=capture(lambda: v2.forward(q,k,v,s,m))
    graphs=[base,g1,g2]
    times=[[],[],[]]
    for i in range(REPEATS):
        for j in range(3):
            idx=(i+j)%3
            times[idx].append(measure(graphs[idx]))
    for _ in range(3):
        q.copy_(torch.randn_like(q))
        base.replay(); g1.replay(); g2.replay(); torch.cuda.synchronize()
        torch.testing.assert_close(out1,expected,atol=5e-3,rtol=5e-3)
        torch.testing.assert_close(out2,expected,atol=5e-3,rtol=5e-3)
        torch.testing.assert_close(out2,out1,atol=2e-3,rtol=2e-3)
    a,b,c=map(statistics.median,times)
    print(f'{rows:4} | {width:5} | {a:11.3f} | {b:10.3f} | {c:10.3f} | {a/c:6.2f}x | {b/c:6.2f}x | PASS',flush=True)

@torch.inference_mode()
def main():
    torch.manual_seed(42)
    v1=load_v1(); v2=load_v2()
    print('GPU:',torch.cuda.get_device_name(0),'PyTorch:',torch.__version__,'CUDA:',torch.version.cuda)
    print(f'FP16 | {OPS} ops/graph | {REPLAYS} replays | {REPEATS} repeats | Hq=14 Hkv=2 D=64')
    print('Rows | Width | Baseline us | V1 us | V2 us | Base/V2 | V1/V2 | Verified')
    for rows in (1,4,8,16,32):
        for width in (64,256,512,1024,2048):
            run(v1,v2,rows,width)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    print('Benchmark completed.')

if __name__=='__main__': main()
