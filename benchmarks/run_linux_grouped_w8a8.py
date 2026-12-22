"""K-group W8A8 and one-sided compensated W8A8 MLP kernel qualification.

Real FP16 activation panels at layers 0/12/23, FP16 stage reference,
ordinary smooth W8A8 control, group 32/64/128/256, and one-sided
compensation. Compare smoothing vs raw group scales at group 64.
Measure quantization and dequantization inside CUDA graph event time.
No engine integration or production dispatch.
"""
from benchmarks.run_linux_fused_mlp import benchmark_stage,rank_stage,main

CONTROL="w8a8_control"
# (group, mode, smoothing, tile), fixed before measurements.
VARIANTS=(
    (32,"plain",True,(32,64,4,3)),
    (64,"plain",True,(64,64,4,3)),
    (128,"plain",True,(64,64,4,3)),
    (256,"plain",True,(64,64,4,3)),
    (64,"plain",False,(64,64,4,3)),
    (64,"activation",True,(32,64,4,3)),
    (64,"weight",True,(32,64,4,3)),
    (128,"activation",True,(64,64,4,3)),
    (128,"weight",True,(64,64,4,3)),
)


def name(v):
    group,mode,smooth,tile=v
    return f"group{group}_{mode}_{'smooth' if smooth else 'raw'}_{'_'.join(map(str,tile))}"


def rank(layers,stage):
    r=rank_stage(layers,stage)
    r["local_accuracy_speed_candidates"]=[]
    if not layers or any(len(l[stage]["sweeps"])!=2 for l in layers):
        return r
    sweeps=[s for l in layers for s in l[stage]["sweeps"]]
    for winner in r["w8a8_speed_only"]:
        n=winner["name"]
        if not n.startswith("group"):
            continue
        ratios=[]
        for s in sweeps:
            base=s["candidates"].get(CONTROL,{})
            cand=s["candidates"][n]
            if base.get("status")!="ok" or len(base.get("panels",[]))!=2 or len(cand.get("panels",[]))!=2:
                break
            for a,b in zip(base["panels"],cand["panels"]):
                e=a["mlp"]["relative_rmse"]
                ratios.append(b["mlp"]["relative_rmse"]/e if e>0 else float("inf"))
        good=(len(ratios)==2*len(sweeps) and max(ratios)<=.25
              and winner["max_mlp_relative_rmse"]<=.0025
              and winner["max_mlp_row_relative_rmse"]<=.01
              and winner["min_mlp_cosine"]>=.9999)
        if good:
            r["local_accuracy_speed_candidates"].append(dict(winner,max_error_fraction=max(ratios)))
    return r


def layer_case(torch,mlp,panels,scales,index,repeats,report,persist):
    from isocline_infer.kernels.w8a8_grouped import grouped,prepare_weight
    from isocline_infer.kernels.w8a8_triton import quantize_weights
    from isocline_infer.kernels.w8a8_fused_swiglu import fused_gate_up
    from isocline_infer.kernels.w8a8_intmm import intmm
    from isocline_infer.models.swiglu_activation import swiglu_activation
    gate_refs=[swiglu_activation(mlp.gate_proj(x),mlp.up_proj(x)) for x in panels]
    down_refs=[mlp.down_proj(x) for x in gate_refs]
    for stage,w,x,ref in (
            ("gate",mlp._packed_gate_up_weight,panels,gate_refs),
            ("down",mlp.down_proj.weight,gate_refs,down_refs)):
        s=scales[f"{index}.{'gate_up' if stage=='gate' else 'down'}"]
        inv=s.reciprocal().contiguous()
        q,sc=quantize_weights(w,input_scale=s)
        is_gate=stage=="gate"
        if is_gate:
            control=lambda z:fused_gate_up(z,q,sc,inverse_scale=inv,tile=(64,64,64,4,3))
        else:
            control=lambda z:intmm(z,q,sc,inverse_scale=inv)
        candidates={CONTROL:("w8a8",control)}
        packs={}
        for variant in VARIANTS:
            g,mode,smooth,tile=variant
            key=(g,smooth)
            if key not in packs:
                residual=any(v[0]==g and v[2]==smooth and v[1]=="weight" for v in VARIANTS)
                packs[key]=prepare_weight(w,g,s if smooth else None,residual=residual)
            pack=packs[key]
            candidates[name(variant)]=("w8a8",
                lambda z,g=g,mode=mode,tile=tile,pack=pack,di=inv if smooth else None:
                    grouped(z,pack,g,inverse_scale=di,mode=mode,gate=is_gate,tile=tile))
        report[stage]={}
        # Packing is offline; every hot-path activation quantization and
        # compensated MMA is timed. Caches are common to both trial orders.
        uniq={t.data_ptr():t for pack in packs.values() for t in pack}
        report[stage]["group_cache_bytes"]=sum(t.numel()*t.element_size() for t in uniq.values())
        benchmark_stage(torch,mlp,stage,x,ref,down_refs,candidates,repeats,persist,
                        report[stage],prime=True)
        del packs,candidates,uniq


if __name__=="__main__":
    main(layer_runner=layer_case,ranker=rank,scope=__doc__)
