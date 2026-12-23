import importlib.util
import unittest
from types import SimpleNamespace
from benchmarks.run_linux_scaling_preflight import parse_cases,budget,pool_blocks,median_fields,legacy_ensure_free,host_case,MIB
from isocline_infer.memory.block_allocator import BlockAllocator,OutOfBlocksError
from isocline_infer.memory.prefix_cache import PrefixCache,PrefixEntry


class Scaling(unittest.TestCase):
    def test_cases_and_budget(self):
        self.assertEqual(len(parse_cases(None)),12)
        self.assertEqual(parse_cases(["32:256","256:1024"]),[(32,256),(256,1024)])
        for vals in (["8:256"],["32:64"],["32:256","32:256"],[]):
            self.assertRaises(ValueError,parse_cases,vals)
        self.assertEqual(pool_blocks(256,1024),16384)
        self.assertEqual(budget(256,1024,4096*MIB,graph=False)["pool_mib"],3072)
        self.assertTrue(budget(256,1024,4096*MIB,graph=False)["admitted"])
        self.assertFalse(budget(256,1024,4000*MIB,graph=False)["admitted"])
        self.assertGreater(budget(32,256,4096*MIB,graph=True)["estimated_pool_peak_mib"],
                           budget(32,256,4096*MIB,graph=False)["estimated_pool_peak_mib"])

    def test_invalid_timings(self):
        self.assertEqual(median_fields([{"x":1.},{"x":3.}]),{"x":2.})
        for rows in ([],[{"x":float("nan")}],[{"x":-1}],[{"x":1},{"y":2}]):
            self.assertRaises(ValueError,median_fields,rows)

    def test_free_fast_path_does_not_scan(self):
        alloc=BlockAllocator(4)
        alloc.allocate(2)
        prefix=PrefixCache(SimpleNamespace(allocator=alloc,block_size=16))
        class NoScan(dict):
            def values(self):
                raise AssertionError("Unexpected prefix scan")
        prefix.entries=NoScan()
        prefix.ensure_free(0)
        prefix.ensure_free(2)
        with self.assertRaises(ValueError):
            prefix.ensure_free(-1)
        with self.assertRaises(AssertionError):
            legacy_ensure_free(prefix,2)
        self.assertEqual(alloc.num_free,2)

    def test_pressure_matches_legacy(self):
        def fixture():
            alloc=BlockAllocator(4)
            a,b,c=alloc.allocate(3)
            alloc.retain(b) # cache + live request
            prefix=PrefixCache(SimpleNamespace(allocator=alloc,block_size=16))
            prefix.entries[b"a"]=PrefixEntry(a,b"a") # cache only
            prefix.entries[b"b"]=PrefixEntry(b,b"b")
            return prefix
        x,y=fixture(),fixture()
        legacy_ensure_free(x,2)
        y.ensure_free(2)
        self.assertEqual(x.allocator.ref_counts,y.allocator.ref_counts)
        self.assertEqual(list(x.entries),list(y.entries))
        self.assertEqual(y.allocator.num_free,2)
        self.assertEqual(x.evictions,y.evictions)
        self.assertRaises(OutOfBlocksError,y.ensure_free,3)
        y.allocator.check_invariants()

    @unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch required")
    def test_actual_host_scheduler_smoke(self):
        import torch
        # Real scheduler and prefix/allocator state, no GPU/LLM necessary.
        for enabled in (False,True):
            old=host_case(torch,4,32,enabled,True,1,2)
            new=host_case(torch,4,32,enabled,False,1,2)
            self.assertEqual(old["trajectory_sha256"],new["trajectory_sha256"])
            self.assertEqual(new["generated_tokens"],12)
            self.assertEqual(new["median"]["ensure_free_calls"],5)
            # No block is completed in this step, so nothing is republished.
            self.assertEqual(new["median"]["publish_calls"],0)


if __name__=="__main__":
    unittest.main()
