"""Experimental INT8 shortlist with FP16 fallback on real direct graphs.

Two fallback implementations: compact uncertain rows after replay, or
fixed-capacity FP16 correction within capture with full FP16 on overflow.
Every uncertain token is recomputed in FP16, but the screen itself is
empirical, not a proof: compare all teacher step outputs to the original
FP16 greedy execution. No production graph or dispatch changes.
"""
from contextlib import contextmanager, ExitStack
import gc
import json
from unittest.mock import patch

from benchmarks.benchmark_cross_engine import digest
from benchmarks.run_linux_attention_quality import logit_metrics,summarize,text_windows
from benchmarks.run_linux_direct_block_ablation import run_arm
from benchmarks.run_linux_high_batch_w8a8 import main,timing_gate

PROFILES=("reference","dynamic","fixed")
REFINED_PROFILES=("reference","dynamic","refined")
TILES={64:(32,128,64,4,3),128:(64,128,64,4,3),256:(64,128,64,4,3)}
CAPACITY={64:16,128:32,256:64}
SHORTLIST=64


def fallback_capacity(rows):
    if rows not in CAPACITY:
        raise ValueError("Unsupported fixed shortlist capacity")
    return CAPACITY[rows]


def fallback_plan(flags,profile):
    """CPU decision on one small, already synchronized mask."""
    if profile not in ("dynamic","fixed","refined") or len(flags) not in CAPACITY:
        raise ValueError("Unsupported fallback profile/rows")
    uncertain=[i for i,clear in enumerate(flags) if not clear]
    if profile in ("dynamic","refined"):
        return dict(uncertain=uncertain,full=False,corrected=len(uncertain),executed_rows=len(uncertain))
    cap=fallback_capacity(len(flags))
    overflow=len(uncertain)>cap
    return dict(uncertain=uncertain,full=overflow,corrected=len(flags) if overflow else len(uncertain),
                executed_rows=cap+(len(flags) if overflow else 0))


def fixed_correct(torch,head,hidden,ids,clear,cap):
    """Fixed shapes: include every uncertain row unless capacity overflow."""
    if cap<1 or cap>hidden.shape[0]:
        raise ValueError("Invalid fixed correction capacity")
    priority=(~clear).to(torch.int32)
    idx=priority.topk(cap,sorted=False).indices
    fp=head(hidden.index_select(0,idx)).argmax(dim=-1)
    values=torch.where(clear.index_select(0,idx),ids.index_select(0,idx),fp)
    # Out-of-place output so the original candidate ids remain distinct.
    return ids.scatter(0,idx,values)


class Prepared:
    def __init__(self,torch,model,scale):
        from isocline_infer.kernels.shortlist_greedy_head import prepare_weight,shortlisted_head
        self.torch=torch
        self.model=model
        self.weight=model.lm_head.weight
        self.version=self.weight._version
        self.bundle=prepare_weight(self.weight,scale)
        self.inverse=scale.reciprocal().contiguous()
        self.screen=shortlisted_head

    def valid(self):
        return (self.weight is self.model.lm_head.weight and self.version==self.weight._version
                and not self.weight.requires_grad)

    @property
    def bytes(self):
        return sum(t.numel()*t.element_size() for t in self.bundle+(self.inverse,))

    def run_refined(self,hidden):
        from isocline_infer.kernels.shortlist_refinement import refined_head
        if (not self.valid() or hidden.ndim!=2 or hidden.shape[0] not in TILES
                or hidden.shape[1]!=896):
            raise RuntimeError("Ineligible refined graph input")
        return refined_head(hidden,self.weight,self.bundle,inverse_scale=self.inverse,
                            tile=TILES[hidden.shape[0]],shortlist=SHORTLIST,rows_tile=16)

    def run(self,hidden):
        if (not self.valid() or hidden.ndim!=2 or hidden.shape[0] not in TILES
                or hidden.shape[1]!=896):
            raise RuntimeError("Ineligible screened graph input")
        return self.screen(hidden,self.weight,self.bundle,inverse_scale=self.inverse,
                           tile=TILES[hidden.shape[0]],shortlist=SHORTLIST)


def proof(stats,profile,b,steps):
    if profile=="reference":
        return not stats["events"] and stats["capture_calls"]==0
    if len(stats["events"])!=steps or stats["capture_calls"]!=3:
        return False
    for e in stats["events"]:
        if len(e["clear"])!=b:
            return False
        expected=fallback_plan(e["clear"],profile)
        if any(e[k]!=v for k,v in expected.items()):
            return False
        if profile=="refined" and not (len(e["uncertain"])<=e.get("initial_uncertain",-1)<=b
                and 0<=e.get("active_tiles",-1)<=e.get("total_tiles",-1)
                and e["total_tiles"]>0):
            return False
    return True


@contextmanager
def attach(registry,prepared,profile,stats):
    """Patch only this benchmark registry after baseline prefill.

    The captured greedy entry retains hidden states and mask. Full-logit
    graph and metadata/allocator remain unchanged. No default dispatch.
    """
    from isocline_infer.models.block_table_decode import block_graph_key
    if (not registry.block_table_graph or registry.entries or profile not in ("dynamic","fixed","refined")
            or registry.model is not prepared.model or not prepared.valid()):
        raise RuntimeError("Requires unused eligible direct graph registry")
    torch=prepared.torch
    original_forward=registry._forward
    original_try=registry.try_forward

    def forward(entry):
        if not entry.greedy or entry.block_metadata is None:
            return original_forward(entry)
        if not prepared.valid():
            raise RuntimeError("Head weights changed before capture")
        model=registry.model
        h=model.model.forward_batch(entry.batch,registry.cache,decode_metadata=entry.block_metadata)
        hidden=h[0].index_select(0,entry.batch.last_indices).contiguous()
        if profile=="refined":
            ids,_,clear,stats_tensor,total_tiles=prepared.run_refined(hidden)
            # Transfer one small fixed report rather than multiple scalars.
            entry.shortlist_report=torch.cat((clear.to(torch.int32),stats_tensor))
            entry.shortlist_total_tiles=total_tiles
        else:
            ids,_,clear=prepared.run(hidden)
        entry.shortlist_hidden=hidden
        entry.shortlist_clear=clear
        stats["capture_calls"]+=1
        if profile=="fixed":
            return fixed_correct(torch,model.lm_head,hidden,ids,clear,fallback_capacity(hidden.shape[0]))
        return ids

    def try_forward(batch,*,greedy=False,decode_only=False):
        if greedy and getattr(batch,"block_decode_metadata",None) is not None and not prepared.valid():
            raise RuntimeError("Head weights changed before replay")
        result=original_try(batch,greedy=greedy,decode_only=decode_only)
        if not greedy or getattr(batch,"block_decode_metadata",None) is None:
            return result
        if result is None:
            raise RuntimeError("Unexpected shortlist graph fallback")
        key=block_graph_key(batch)
        if key is None:
            raise RuntimeError("Ineligible shortlist graph key")
        entry=registry.entries[(*key,True,"block")]
        hidden=entry.shortlist_hidden
        # Synchronize once for the small mask. Actual fallback launches and
        # host overhead are inside executor timing; no logits copied to host.
        extra={}
        if profile=="refined":
            report=entry.shortlist_report.cpu().tolist()
            flags=[bool(v) for v in report[:-2]]
            extra=dict(initial_uncertain=report[-2],active_tiles=report[-1],
                       total_tiles=entry.shortlist_total_tiles)
        else:
            flags=entry.shortlist_clear.cpu().tolist()
        plan=fallback_plan(flags,profile)
        if plan["full"]:
            result=registry.model.lm_head(hidden).argmax(dim=-1)
        elif profile in ("dynamic","refined") and plan["uncertain"]:
            idx=torch.tensor(plan["uncertain"],device=hidden.device,dtype=torch.long)
            fp=registry.model.lm_head(hidden.index_select(0,idx)).argmax(dim=-1)
            result.index_copy_(0,idx,fp)
        stats["events"].append(dict(clear=flags,**plan,**extra))
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(registry,"_forward",forward))
        stack.enter_context(patch.object(registry,"try_forward",try_forward))
        yield


def prepare(torch,model,scales):
    # The common harness calibrates smooth MLP by default; this runner's
    # main explicitly selects smooth_head instead.
    with torch.no_grad():
        return [Prepared(torch,model,scales["head"])]


def run_profile(torch,model,prepared,rows,b,c,a,profile):
    stats=dict(capture_calls=0,events=[])
    kwargs={}
    if profile!="reference":
        kwargs["graph_override"]=lambda registry:attach(registry,prepared,profile,stats)
    result,probe=run_arm(torch,model,rows,b,c,a.warmup,a.steps,True,graph=True,**kwargs)
    if result["status"]=="ok" and not proof(stats,profile,b,a.warmup+a.steps):
        raise RuntimeError("Incomplete shortlist graph/fallback proof")
    result["shortlist"]=stats
    return result,probe


def compare_greedy(reference,candidate,sources):
    if len(reference)!=len(candidate["greedy"]) or len(reference)!=len(candidate["shortlist"]["events"]):
        raise ValueError("Incomplete greedy trajectory")
    mismatches=[];clear_count=0
    for step,(ar,br,e) in enumerate(zip(reference,candidate["greedy"],candidate["shortlist"]["events"])):
        if len(ar)!=len(br) or len(ar)!=len(e["clear"]):
            raise ValueError("Incomplete greedy rows")
        clear_count+=sum(e["clear"])
        for i,(a,b) in enumerate(zip(ar,br)):
            if a!=b:
                mismatches.append(dict(step=step,row=i,source=i%sources,reference=a,candidate=b,
                                       screen_clear=e["clear"][i],full_fallback=e["full"]))
    events=candidate["shortlist"]["events"]
    total=sum(len(e["clear"]) for e in events)
    return dict(rows=total,clear_rows=clear_count,uncertain_rows=total-clear_count,
                fallback_rows=sum(e["corrected"] for e in events),
                fp16_projection_rows=sum(e["executed_rows"] for e in events),
                full_fallback_steps=sum(e["full"] for e in events),mismatches=len(mismatches),
                clear_mismatches=sum(m["screen_clear"] for m in mismatches),
                distinct_source_steps=len({(m["step"],m["source"]) for m in mismatches}),
                initial_uncertain_rows=sum(e.get("initial_uncertain",len(e["uncertain"])) for e in events),
                active_refinement_tiles=sum(e.get("active_tiles",0) for e in events),
                total_refinement_tiles=sum(e.get("total_tiles",0) for e in events),
                details=mismatches)


def case_runner(torch,model,prepared,tok,b,c,a,case,persist,*,profiles=PROFILES,**unused):
    rows=text_windows(tok,c+1,a.sources)
    case.update(prompt_sha256=digest(rows),timings=[],qualification={})
    for order in (profiles,tuple(reversed(profiles))):
        sweep=dict(order=list(order),arms={})
        case["timings"].append(sweep);persist()
        probes={}
        for profile in order:
            arm,probe=run_profile(torch,model,prepared[0],rows,b,c,a,profile)
            sweep["arms"][profile]=arm
            persist()
            if arm["status"]!="ok":
                return
            probes[profile]=probe
            print("SHORTLIST_GRAPH",b,c,profile,arm["executor_output_tps"],flush=True)
        labels=torch.tensor([rows[i%len(rows)][c-a.warmup-a.steps] for i in range(b)],dtype=torch.long)
        ref=sweep["arms"]["reference"]
        for profile in profiles[1:]:
            arm=sweep["arms"][profile]
            probe_metrics=summarize([logit_metrics(torch,probes["reference"],probes[profile],labels)])
            greedy=compare_greedy(ref["greedy"],arm,a.sources)
            arm["vs_reference"]=dict(full_logit_probe=probe_metrics,greedy=greedy)
            print("SHORTLIST_GRAPH_QUALITY",b,c,profile,
                  json.dumps({k:v for k,v in greedy.items() if k!="details"}),flush=True)
        del probes
        persist()
    for profile in profiles[1:]:
        q=timing_gate([r["arms"] for r in case["timings"]],profile,profiles=profiles)
        match=all(s["arms"][profile]["vs_reference"]["full_logit_probe"]["bitwise_exact"]
                  and s["arms"][profile]["vs_reference"]["greedy"]["mismatches"]==0
                  for s in case["timings"])
        q.update(observed_greedy_parity=match,
                 experiment_qualified=match and q["speed_qualified"],
                 production_qualified=False)
        case["qualification"][profile]=q
    persist()
    print("SHORTLIST_GRAPH_CASE",b,c,json.dumps(case["qualification"]),flush=True)
    gc.collect();torch.cuda.empty_cache()


if __name__=="__main__":
    main(scope=__doc__,profiles=PROFILES,prepare=prepare,case_fn=case_runner,
         calibration_mode="smooth_head",allowed_rows=tuple(TILES),
         report_name="shortlist_graph.json")
