import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from isocline_infer.models.w4a8_mlp_selective import (
    eligible_pairs,mask_for,normalize_mask,rank_pairs,check_calls,activate_mask,
)
from benchmarks.run_linux_g32_mlp_selective import acceptable,choose_candidates,calibration_prompts


class Policy(unittest.TestCase):
    def test_masks_exact_width(self):
        self.assertEqual(len(eligible_pairs(4)),48)
        self.assertEqual(len(eligible_pairs(32)),24)
        self.assertEqual(eligible_pairs(1),[])
        self.assertEqual(mask_for([(3,"down"),(1,"down"),(3,"gate_up")],4),
                         {"gate_up":[3],"down":[1,3]})
        for pairs,b in (([(2,"gate_up")],32), ([(24,"down")],4), ([(1,"down"),(1,"down")],16),
                        ([(True,"down")],4), ([(1,"unknown")],4), ([(1,"down")],1)):
            with self.assertRaises(ValueError):
                mask_for(pairs,b)

    def test_rank_sensitivity_per_saved_time(self):
        scores={p:{"mean_squared_relative_rmse":.04,"max_relative_rmse":.2} for p in eligible_pairs(4)}
        scores[2,"gate_up"]={"mean_squared_relative_rmse":.0001,"max_relative_rmse":.02}
        gains={"gate_up":.04,"down":.02}
        order=rank_pairs(scores,gains,4)
        self.assertEqual(order[0],(2,"gate_up"))
        self.assertEqual(order[-1][1],"down")
        self.assertEqual(set(order),set(scores))
        scores[2,"gate_up"]["mean_squared_relative_rmse"]=math.nan
        self.assertRaises(ValueError,rank_pairs,scores,gains,4)

    def test_exact_call_accounting(self):
        mask=mask_for([(2,"down"),(2,"gate_up"),(17,"down")],16)
        state={"mode":"selective","layers":{str(i):{} for i in range(24)}}
        state["layers"]["2"]={"gate_up:16":1,"down:16":3}
        state["layers"]["17"]={"down:16":3}
        self.assertTrue(check_calls(state,mask,16))
        state["layers"]["5"]={"down:16":1}
        self.assertFalse(check_calls(state,mask,16))
        state["layers"]["5"]={}
        state["layers"]["17"]["down:16"]=0
        self.assertFalse(check_calls(state,mask,16))

    def test_calibration_stricter_than_eval(self):
        r=dict(checkpoints=1024,max_relative_rmse=.13,min_cosine=.992,top1_mismatches=80)
        self.assertTrue(acceptable(r,1024))
        self.assertFalse(acceptable(r,1024,calibration=True))
        r.update(max_relative_rmse=.1,min_cosine=.995)
        self.assertTrue(acceptable(r,1024,calibration=True))
        self.assertFalse(acceptable(r,1023))

    def test_calibration_only_selection(self):
        profiles=[dict(budget=n,estimated_saved_ms=v,passed=p) for n,v,p in
                  ((6,.1,True),(12,.3,True),(18,.5,True),(24,.9,False))]
        self.assertEqual([r["budget"] for r in choose_candidates(profiles)],[18,12])
        self.assertEqual(choose_candidates([profiles[-1]]),[])

    def test_distinct_calibration_contexts(self):
        class Tok:
            def encode_chat(self,rows):
                return list(rows[0]["content"].encode())
        corpus=tuple(f"Text number {i:02}" for i in range(24))
        rows=calibration_prompts(Tok(),corpus)
        self.assertEqual(len({tuple(r) for r in rows}),32)
        self.assertTrue(all(len(r)==128 for r in rows))

    def test_activate_mask_static_selection(self):
        # Test orchestration without importing torch on a host-only runner.
        import sys
        module=SimpleNamespace(activate=lambda m,mode: setattr(m,"w4a8_mlp_mode",mode))
        layers=[SimpleNamespace(mlp=SimpleNamespace(w4a8_mlp=SimpleNamespace())) for _ in range(24)]
        model=SimpleNamespace(model=SimpleNamespace(layers=layers))
        mask=mask_for([(2,"gate_up"),(3,"down"),(5,"gate_up"),(5,"down")],4)
        with patch.dict(sys.modules,{"isocline_infer.models.w4a8_mlp_model":module}):
            activate_mask(model,mask,4)
        modes=[l.mlp.w4a8_mlp.mode for l in layers]
        self.assertEqual((modes[2],modes[3],modes[5],modes[6]),("gate","down","both","off"))
        self.assertTrue(all(l.mlp.w4a8_mlp.selected_width==4 for l in layers))
        self.assertEqual(model.w4a8_mlp_mode,"selective")


if __name__=="__main__":
    unittest.main()
