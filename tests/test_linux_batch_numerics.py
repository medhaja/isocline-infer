import unittest

from benchmarks.run_linux_batch_numerics import LAYOUTS, groups, quality_summary, select_trial


class BatchNumericsTests(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(groups(32,16),[(0,16),(16,32)])
        self.assertEqual(groups(5,2),[(0,2),(2,4),(4,5)])
        self.assertEqual(LAYOUTS["prefill_4096_decode_32"],(32,32))
        self.assertEqual(LAYOUTS["prefill_2048_decode_32"],(16,32))
        for bad in (0,33,-1):
            with self.assertRaises(ValueError):
                groups(32,bad)

    def test_select_exact_trial(self):
        c=dict(concurrency=32,prompt_tokens=128,cap=32,repeat=1,requests=[{}]*32)
        self.assertEqual(select_trial(dict(cases=[c]),1),c)
        with self.assertRaises(ValueError):
            select_trial(dict(cases=[c]),2)
        with self.assertRaises(ValueError):
            select_trial(dict(cases=[c,c]),1)

    def test_quality_summary(self):
        base=dict(request_index=0,step=0,reference_top1=2,actual_top1=2,
                  reference_margin=.1,actual_margin=.1,max_abs_error=0.,
                  relative_rmse=0.,cosine=1.,top5_overlap=1.)
        changed=dict(base,step=1,actual_top1=3,max_abs_error=.05,
                     relative_rmse=.004,cosine=.999,top5_overlap=.8)
        q=quality_summary([base,changed],2)
        self.assertEqual(q["top1_mismatches"],1)
        self.assertEqual(q["exact_logit_rows"],1)
        self.assertEqual(q["max_reference_margin_on_mismatch"],.1)
        self.assertAlmostEqual(q["mean_top5_overlap"],.9)
        self.assertFalse(q["strict_teacher_forced_top1_match"])
        self.assertTrue(quality_summary([base],1)["strict_teacher_forced_top1_match"])
        with self.assertRaises(ValueError):
            quality_summary([base,base],2)

    def test_logit_math_cpu_if_torch_present(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch not installed in host test environment")
        from benchmarks.run_linux_batch_numerics import compare_logits
        ref=torch.tensor([[1.,2.,3.,4.,5.,6.]])
        actual=ref.clone()
        rows=compare_logits(torch,actual,ref,0,0)
        self.assertEqual(rows[0]["reference_top1"],5)
        self.assertEqual(rows[0]["actual_top1"],5)
        self.assertEqual(rows[0]["max_abs_error"],0.)
        actual[0,4]=8.
        rows=compare_logits(torch,actual,ref,0,0)
        self.assertEqual(rows[0]["actual_top1"],4)
        self.assertEqual(rows[0]["reference_margin"],1.)
        self.assertEqual(rows[0]["max_abs_error"],3.)
        actual[0,0]=float("nan")
        with self.assertRaises(RuntimeError):
            compare_logits(torch,actual,ref,0,0)


if __name__=="__main__":
    unittest.main()
