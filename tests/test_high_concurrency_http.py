import copy
import unittest
from types import SimpleNamespace
from benchmarks.run_linux_high_concurrency_http import (
    check_options,geometry,launch_command,isocline_overrides,iso_wave_metrics,compare_sweep,ENGINES)
from benchmarks.benchmark_cross_engine import digest


def arg(cmd,name):return cmd[cmd.index(name)+1]


class Host(unittest.TestCase):
    def test_geometry_exact_block_rounding(self):
        for c in (32,64,128,256):
            for p,o in ((128,32),(129,33),(384,128),(128,384)):
                g=geometry(c,p,o)
                self.assertEqual(g["blocks"],c*((p+o+15)//16+1))
                self.assertEqual(g["slots"],16*g["blocks"])
                self.assertEqual(g["kv_mib"],g["slots"]*12288/1024**2)
        for args in ((16,128,32),(256,385,128),(256,128,0),(128,128,385),(128,256,257)):
            with self.assertRaises(ValueError):geometry(*args)

    def test_option_validation(self):
        args=([32,64,128,256],128,32,256,2,list(ENGINES),1)
        self.assertEqual(check_options(*args)["concurrency"],256)
        for conc,req in (([64,32],256),([32,32],256),([256],128),([],256)):
            with self.assertRaises(ValueError):
                check_options(conc,128,32,req,2,list(ENGINES),1)
        with self.assertRaises(ValueError):
            check_options([32],128,32,32,1,["vllm","vllm"],1)

    def test_matched_vllm_sglang_launch_geometry(self):
        g=geometry(256,128,32)
        v=launch_command("vllm","model",8011,g)
        s=launch_command("sglang","model",8011,g,"/env/bin/python")
        self.assertEqual(arg(v,"--max-num-seqs"),"256")
        self.assertEqual(arg(s,"--max-running-requests"),"256")
        self.assertEqual(arg(v,"--max-num-batched-tokens"),"2048")
        self.assertEqual(arg(s,"--max-prefill-tokens"),"2048")
        self.assertEqual(arg(v,"--num-gpu-blocks-override"),str(g["blocks"]))
        self.assertEqual(arg(s,"--max-total-tokens"),str(g["slots"]))
        self.assertEqual(arg(v,"--dtype"),arg(s,"--dtype"))
        self.assertIn("--no-enable-prefix-caching",v)
        self.assertIn("--disable-radix-cache",s)
        self.assertEqual(arg(s,"--cuda-graph-max-bs"),"256")
        self.assertEqual(arg(v,"--host"),"127.0.0.1")
        self.assertEqual(arg(s,"--host"),"127.0.0.1")

    def test_iso_profiles_are_fp16_and_only_coverage_changes(self):
        g=geometry(256,128,32)
        r=isocline_overrides("isocline_reference",g)
        c=isocline_overrides("isocline_complete",g)
        self.assertEqual({k for k in r if r[k]!=c[k]},
            {"ISOCLINE_INFER_MAX_DECODE_GRAPHS","ISOCLINE_INFER_EXPERIMENTAL_GRAPH_COVERAGE",
             "ISOCLINE_INFER_SHARED_GRAPH_MEMORY","ISOCLINE_INFER_WARMUP",
             "ISOCLINE_INFER_BLOCK_TABLE_ANY_LENGTHS"})
        self.assertEqual(c["ISOCLINE_INFER_WEIGHT_QUANTIZATION"],"fp16")
        self.assertEqual(c["ISOCLINE_INFER_KV_CACHE_DTYPE"],"fp16")
        self.assertEqual(c["ISOCLINE_INFER_W8A8_MODE"],"off")
        self.assertEqual(c["ISOCLINE_INFER_EXPERIMENTAL_DECODE_ROPE"],"off")
        self.assertEqual(c["ISOCLINE_INFER_MAX_DECODE_GRAPHS"],"36")
        self.assertEqual(arg(launch_command("isocline_complete","model",8011,g),"--concurrency"),"256")

    @staticmethod
    def report(tps,full=True,text="a"):
        return dict(complete=True,workload_sha256="test",runs=[
            dict(id="one",prompt_tokens=128,concurrency=32,cap=2,repeat=1,
                rows=[dict(index=0,text_sha256=text)],
                summary=dict(fixed_budget_qualified=full,actual_output_tps=tps,
                ttft=dict(p50_ms=1,p95_ms=2),post_first_per_token=dict(p95_ms=3),
                output_tokens=2,early_or_nonlength=int(not full),input_tokens=128))])

    def test_pair_gates_independent_of_other_engines_and_order(self):
        g=geometry(32,128,32)
        reports=dict(vllm=self.report(100),isocline_complete=self.report(200),
                     sglang=self.report(50,False))
        rec=[dict(engine=e,complete=True,capacity=dict(verified=True,observed_slots=g["slots"]))
             for e in reports]
        rec[0]["capacity"]["observed_slots"]+=16
        q=compare_sweep(reports,rec,g)
        a=q["vllm_vs_isocline_complete"][0]
        self.assertEqual(a["second_over_first"],.5)
        self.assertFalse(a["capacity_matched"])
        self.assertFalse(a["production_qualified"])
        self.assertEqual(a["engines"]["vllm"]["median_ttft_p95_ms"],2)
        b=q["sglang_vs_isocline_complete"][0]
        self.assertFalse(b["fixed_budget_qualified"])
        self.assertNotIn("second_over_first",b)
        self.assertEqual(q,compare_sweep(dict(reversed(list(reports.items()))),rec,g))

    def test_rendered_text_parity_not_production_qualification(self):
        g=geometry(32,128,32)
        r=dict(isocline_reference=self.report(100),isocline_complete=self.report(200,text="b"))
        q=compare_sweep(r,[],g)["isocline_complete_vs_isocline_reference"][0]
        self.assertEqual(q["rendered_text_equal_requests"],0)
        self.assertEqual(q["rendered_text_total_requests"],1)
        self.assertFalse(q["production_qualified"])

    def test_iso_activation_and_accounting(self):
        g=geometry(32,128,32)
        def snap(after):
            graph=dict(replays=int(after),fallbacks=int(after),real_rows=int(after),captures=int(after),
                fallback_reasons={"prefill_or_mixed":int(after)},padding_rows=0,
                block_table_graph_enabled=True,dynamic_block_graph_enabled=True,
                block_table_graph_replays=int(after),exact_fallback_capacity=0)
            s=dict(iterations=2*int(after),generated_tokens=2*int(after),preemptions=0,
                mean_batch_tokens=3,mean_batch_requests=1,decode_isolation_enabled=False,
                peak_running_requests=32,kv=dict(decode_graphs=graph,
                  free_blocks=g["blocks"],used_physical_blocks=0,
                  packed_batch_metadata=dict(mixed_prefill_tokens=128*int(after),
                                             mixed_prefill_builds=int(after))))
            return dict(case="one",phase="after_measured" if after else "after_warmup",metrics=dict(scheduler=s))
        a,b=snap(False),snap(True)
        r=self.report(100)
        q=iso_wave_metrics([a,b],r,g)[0]
        self.assertEqual(q["native_prefill_fraction"],1.)
        self.assertEqual(q["direct_graph_replays"],1)
        invalid=copy.deepcopy(b)
        invalid["metrics"]["scheduler"]["kv"]["free_blocks"]-=1
        with self.assertRaises(ValueError):iso_wave_metrics([a,invalid],r,g)
        invalid=copy.deepcopy(b)
        invalid["metrics"]["scheduler"]["kv"]["packed_batch_metadata"]["mixed_prefill_tokens"]=129
        with self.assertRaises(ValueError):iso_wave_metrics([a,invalid],r,g)
